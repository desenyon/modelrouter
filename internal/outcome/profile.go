// Package outcome learns per-arm quality and cost from fully scored prompts.
// It uses the same local embeddings as the gateway. No prompt or answer text
// is retained in the serving index.
package outcome

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/desenyon/modelrouter/internal/catalog"
	"github.com/desenyon/modelrouter/internal/embed"
	"github.com/desenyon/modelrouter/internal/predict"
)

type Arm struct {
	Model  string `json:"model"`
	Effort string `json:"effort,omitempty"`
}

func (a Arm) String() string {
	if a.Effort != "" {
		return a.Model + "@" + a.Effort
	}
	return a.Model
}

type Result struct {
	Score float64 `json:"score"`
	Cost  float64 `json:"cost_usd"`
}

type Row struct {
	Prompt  string
	Results map[Arm]Result
}

type record struct {
	Prompt  string `json:"prompt"`
	Results []struct {
		Arm
		Score *float64 `json:"score"`
		Cost  *float64 `json:"cost_usd"`
	} `json:"results"`
}

func Load(path string, cat *catalog.Catalog) ([]Row, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows, err := Read(f, cat)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return rows, nil
}

// Read requires a rectangular matrix. Missing outcomes are never imputed as
// failures or silently dropped. Effort is part of the identity.
func Read(r io.Reader, cat *catalog.Catalog) ([]Row, error) {
	var rows []Row
	seen := map[[32]byte]bool{}
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 2<<20)
	for line := 1; sc.Scan(); line++ {
		if len(bytes.TrimSpace(sc.Bytes())) == 0 {
			continue
		}
		var rec record
		d := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		d.DisallowUnknownFields()
		if err := d.Decode(&rec); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		if d.Decode(new(any)) != io.EOF {
			return nil, fmt.Errorf("line %d: expected one JSON object", line)
		}
		key := fingerprint(rec.Prompt)
		if strings.TrimSpace(rec.Prompt) == "" || seen[key] {
			return nil, fmt.Errorf("line %d: empty or duplicate prompt", line)
		}
		seen[key] = true
		if len(rec.Results) < 2 || len(rec.Results) > 128 || len(rows) >= 20000 {
			return nil, fmt.Errorf("line %d: expected 2–128 arms and at most 20000 prompts", line)
		}
		row := Row{Prompt: rec.Prompt, Results: make(map[Arm]Result, len(rec.Results))}
		for _, x := range rec.Results {
			m, ok := cat.Lookup(x.Model)
			if !ok || m.ID != x.Model || !m.Enabled {
				return nil, fmt.Errorf("line %d: expected enabled canonical model ID, got %q", line, x.Model)
			}
			if (len(m.Efforts) > 0 && !m.SupportsEffort(x.Effort)) || (len(m.Efforts) == 0 && x.Effort != "") {
				return nil, fmt.Errorf("line %d: missing or unsupported effort for %s", line, x.Model)
			}
			if x.Score == nil || *x.Score < 0 || *x.Score > 1 || x.Cost == nil || *x.Cost < 0 || *x.Cost > 1e9 {
				return nil, fmt.Errorf("line %d: %s requires score in [0,1] and cost_usd in [0,1e9]", line, x.Arm)
			}
			if _, dup := row.Results[x.Arm]; dup {
				return nil, fmt.Errorf("line %d: duplicate arm %s", line, x.Arm)
			}
			row.Results[x.Arm] = Result{*x.Score, *x.Cost}
		}
		if len(rows) > 0 && !SameArms(row.Results, rows[0].Results) {
			return nil, fmt.Errorf("line %d: different model/effort set", line)
		}
		rows = append(rows, row)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("no outcome rows")
	}
	return rows, nil
}

func SameArms(a, b map[Arm]Result) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if _, ok := b[k]; !ok {
			return false
		}
	}
	return true
}

func fingerprint(s string) [32]byte {
	return sha256.Sum256([]byte(strings.Join(strings.Fields(strings.ToLower(s)), " ")))
}

type Fit struct {
	K      int     `json:"k"`
	Weight float64 `json:"local_weight"`
}

type Summary struct {
	Rows  int `json:"rows"`
	Arms  int `json:"arms"`
	Score Fit `json:"score"`
	Cost  Fit `json:"cost"`
}

type Estimates struct {
	Summary
	Similarity float64        `json:"max_similarity"`
	Results    map[Arm]Result `json:"-"`
}

// Profile is immutable once fitted. Columns are aligned across all rows so
// each nearest-neighbor search serves every model and effort at once.
type Profile struct {
	Summary
	arms   []Arm
	vecs   [][]float32
	values [][]Result
	sums   []Result
	seen   map[[32]byte]bool
}

func (p *Profile) Contains(prompt string) bool { return p.seen[fingerprint(prompt)] }

func (p *Profile) Means() map[Arm]Result {
	out := make(map[Arm]Result, len(p.arms))
	for j, a := range p.arms {
		out[a] = p.sums[j].divide(p.Rows)
	}
	return out
}

func (v Result) divide(n int) Result { return Result{v.Score / float64(n), v.Cost / float64(n)} }

// Train consumes validated Read output. Choose how much local retrieval to
// use separately for score and cost, using only training-set residuals.
func Train(rows []Row, em predict.Embedder) (*Profile, error) {
	if len(rows) < 2 {
		return nil, fmt.Errorf("need at least two training prompts")
	}
	p := &Profile{seen: map[[32]byte]bool{}}
	for a := range rows[0].Results {
		p.arms = append(p.arms, a)
	}
	slices.SortFunc(p.arms, func(a, b Arm) int {
		if a.Model != b.Model {
			return strings.Compare(a.Model, b.Model)
		}
		return strings.Compare(a.Effort, b.Effort)
	})
	p.Rows, p.Arms = len(rows), len(p.arms)
	p.sums = make([]Result, p.Arms)
	for i, row := range rows {
		v := make([]float32, em.Dim())
		if em.EncodeInto(row.Prompt, v) == 0 {
			return nil, fmt.Errorf("cannot embed training prompt %d", i+1)
		}
		p.vecs = append(p.vecs, v)
		p.seen[fingerprint(row.Prompt)] = true
		ys := make([]Result, p.Arms)
		for j, a := range p.arms {
			y := row.Results[a]
			ys[j] = y
			p.sums[j].Score += y.Score
			p.sums[j].Cost += y.Cost
		}
		p.values = append(p.values, ys)
	}
	p.fit()
	return p, nil
}

type hit struct {
	idx int
	sim float32
}

func (p *Profile) nearest(v []float32, k, skip int) []hit {
	hits := make([]hit, 0, k)
	for i, x := range p.vecs {
		if i == skip {
			continue
		}
		sim := embed.Dot(x, v)
		if len(hits) == k && hits[k-1].sim >= sim {
			continue
		}
		if len(hits) < k {
			hits = append(hits, hit{})
		}
		j := len(hits) - 1
		for j > 0 && hits[j-1].sim < sim {
			hits[j] = hits[j-1]
			j--
		}
		hits[j] = hit{i, sim}
	}
	return hits
}

// A bounded linear regression through the origin estimates a shrinkage
// weight for local-minus-global predictions. Zero recovers a fixed prior.
type residuals struct{ xx, xy float64 }

func (r *residuals) add(global, local, actual float64) {
	x := local - global
	r.xx += x * x
	r.xy += x * (actual - global)
}

func (r residuals) improvement() (gain, weight float64) {
	if r.xx < 1e-12 {
		return 0, 0
	}
	w := min(1, max(0, r.xy/r.xx))
	return 2*w*r.xy - w*w*r.xx, w
}

func (p *Profile) fit() {
	ks := []int{1, 4, 16, 64}
	// Fit score weights on *relative* success. A hard prompt that lowers
	// all scores equally provides no signal about which model to select.
	centers := make([]float64, p.Rows)
	var total float64
	for i, ys := range p.values {
		for _, y := range ys {
			centers[i] += y.Score
		}
		centers[i] /= float64(p.Arms)
		total += centers[i]
	}
	scores, costs := make([]residuals, len(ks)), make([]residuals, len(ks))
	// Deterministically bound startup work for large profiles.
	n := min(p.Rows, 256)
	for i := range n {
		skip := i * p.Rows / n
		hits := p.nearest(p.vecs[skip], min(64, p.Rows-1), skip)
		for j, y := range p.values[skip] {
			sum := p.sums[j]
			global := Result{sum.Score - y.Score, sum.Cost - y.Cost}.divide(p.Rows - 1)
			var local Result
			var center float64
			next := 0
			for rank, h := range hits {
				x := p.values[h.idx][j]
				local.Score += x.Score
				center += centers[h.idx]
				local.Cost += x.Cost
				if rank+1 == ks[next] {
					avg := local.divide(rank + 1)
					scores[next].add(global.Score-(total-centers[skip])/float64(p.Rows-1),
						avg.Score-center/float64(rank+1), y.Score-centers[skip])
					costs[next].add(global.Cost, avg.Cost, y.Cost)
					next++
				}
			}
		}
	}
	best := func(rs []residuals) Fit {
		var chosen Fit
		var gain float64
		for i, r := range rs {
			if g, w := r.improvement(); g > gain {
				chosen, gain = Fit{ks[i], w}, g
			}
		}
		return chosen
	}
	p.Score, p.Cost = best(scores), best(costs)
}

func (p *Profile) Estimate(v []float32) *Estimates {
	out := &Estimates{Summary: p.Summary, Results: p.Means()}
	k := max(p.Score.K, p.Cost.K)
	if k == 0 || embed.Dot(v, v) == 0 {
		return out
	}
	hits := p.nearest(v, k, -1)
	out.Similarity = math.Min(1, float64(hits[0].sim))
	for j, a := range p.arms {
		x := out.Results[a]
		var sum Result
		for i, h := range hits {
			y := p.values[h.idx][j]
			sum.Score += y.Score
			sum.Cost += y.Cost
			if i+1 == p.Score.K {
				x.Score += p.Score.Weight * (sum.Score/float64(i+1) - x.Score)
			}
			if i+1 == p.Cost.K {
				x.Cost += p.Cost.Weight * (sum.Cost/float64(i+1) - x.Cost)
			}
		}
		out.Results[a] = x
	}
	return out
}

func (p *Profile) HasModel(id string) bool {
	for _, a := range p.arms {
		if a.Model == id {
			return true
		}
	}
	return false
}
