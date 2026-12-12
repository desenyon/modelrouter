// Package outcome learns per-arm quality, cost and latency from fully scored prompts.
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
	Score     float64 `json:"score"`
	Cost      float64 `json:"cost_usd"`
	LatencyMS float64 `json:"latency_ms,omitempty"`
}

type Row struct {
	Group   string
	Prompt  string
	Results map[Arm]Result
}

type record struct {
	Group   string `json:"group,omitempty"`
	Prompt  string `json:"prompt"`
	Results []struct {
		Arm
		Score     *float64 `json:"score"`
		Cost      *float64 `json:"cost_usd"`
		LatencyMS *float64 `json:"latency_ms"`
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
	var latency *bool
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
		if len(rec.Group) > 256 || (len(rows) > 0 && (rec.Group == "") != (rows[0].Group == "")) {
			return nil, fmt.Errorf("line %d: supply group for all prompts or none (max 256 bytes)", line)
		}
		row := Row{Group: rec.Group, Prompt: rec.Prompt, Results: make(map[Arm]Result, len(rec.Results))}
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
			y := Result{Score: *x.Score, Cost: *x.Cost}
			if latency == nil {
				latency = new(x.LatencyMS != nil)
			}
			if *latency != (x.LatencyMS != nil) {
				return nil, fmt.Errorf("line %d: supply latency_ms for every result or none", line)
			}
			if x.LatencyMS != nil {
				if *x.LatencyMS <= 0 || *x.LatencyMS > 86400000 {
					return nil, fmt.Errorf("line %d: latency_ms must be positive and at most one day", line)
				}
				y.LatencyMS = *x.LatencyMS
			}
			row.Results[x.Arm] = y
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
	Component
	Secondary *Component `json:"secondary,omitempty"`
}

func (c Component) String() string {
	switch {
	case c.Weight == 0:
		return "global"
	case c.Lambda > 0:
		return fmt.Sprintf("ridge(λ=%g)×%.2f", c.Lambda, c.Weight)
	case c.Group:
		return fmt.Sprintf("group(k=%d)×%.2f", c.K, c.Weight)
	default:
		return fmt.Sprintf("neighbors(k=%d)×%.2f", c.K, c.Weight)
	}
}
func (f Fit) String() string {
	if f.Secondary != nil {
		return f.Component.String() + " + " + f.Secondary.String()
	}
	return f.Component.String()
}

type Component struct {
	Group  bool    `json:"group_vote,omitempty"`
	Lambda float64 `json:"ridge_lambda,omitempty"`
	K      int     `json:"k"`
	Weight float64 `json:"local_weight"`
}

type Summary struct {
	Rows    int  `json:"rows"`
	Arms    int  `json:"arms"`
	Score   Fit  `json:"score"`
	Cost    Fit  `json:"cost"`
	Latency *Fit `json:"latency,omitempty"`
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
	models map[float64]*linear
	labels []int
	groups []group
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

func (v Result) divide(n int) Result {
	return Result{v.Score / float64(n), v.Cost / float64(n), v.LatencyMS / float64(n)}
}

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
		p.vecs = append(p.vecs, withStructure(v, row.Prompt))
		p.seen[fingerprint(row.Prompt)] = true
		ys := make([]Result, p.Arms)
		for j, a := range p.arms {
			y := row.Results[a]
			ys[j] = y
			p.sums[j].Score += y.Score
			p.sums[j].Cost += y.Cost
			p.sums[j].LatencyMS += y.LatencyMS
		}
		p.values = append(p.values, ys)
	}
	p.indexGroups(rows)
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
func (p *Profile) HasModel(id string) bool {
	for _, a := range p.arms {
		if a.Model == id {
			return true
		}
	}
	return false
}
