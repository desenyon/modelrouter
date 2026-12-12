package outcome

import (
	"math"
	"slices"

	"github.com/desenyon/modelrouter/internal/embed"
	"github.com/desenyon/modelrouter/internal/linalg"
)

// linear predicts every arm and target with a single factorization. The
// intercept is unpenalized. Only the selected coefficient matrices survive.
type linear struct {
	coef [][]Result
}

func vector(v []float32) []float64 {
	x := make([]float64, len(v)+1)
	for i, a := range v {
		x[i] = float64(a)
	}
	x[len(v)] = 1
	return x
}

func (p *Profile) regress(lambdas []float64) (map[float64]*linear, map[float64][]float64) {
	d := len(p.vecs[0]) + 1
	gram := make([]float64, d*d)
	rhs := make([][]float64, p.Arms*3)
	for j := range rhs {
		rhs[j] = make([]float64, d)
	}
	for i, v := range p.vecs {
		x := vector(v)
		for j, a := range x {
			row := gram[j*d : j*d+j+1]
			for k := range row {
				row[k] += a * x[k]
			}
		}
		for j, y := range p.values[i] {
			q, c, l := rhs[3*j], rhs[3*j+1], rhs[3*j+2]
			for k, a := range x {
				q[k] += a * y.Score
				c[k] += a * y.Cost
				l[k] += a * y.LatencyMS
			}
		}
	}
	models := map[float64]*linear{}
	factors := map[float64][]float64{}
	for _, lambda := range lambdas {
		g := slices.Clone(gram)
		for j := 0; j < d-1; j++ {
			g[j*d+j] += lambda
		}
		L := linalg.Cholesky(g, d)
		factors[lambda] = L
		m := &linear{coef: make([][]Result, p.Arms)}
		for j := range m.coef {
			q, c, l := linalg.Solve(L, d, rhs[3*j]), linalg.Solve(L, d, rhs[3*j+1]), linalg.Solve(L, d, rhs[3*j+2])
			m.coef[j] = make([]Result, d)
			for k := range q {
				m.coef[j][k] = Result{q[k], c[k], l[k]}
			}
		}
		models[lambda] = m
	}
	return models, factors
}

func (m *linear) predict(x []float64, j int) Result {
	var r Result
	for i, b := range m.coef[j] {
		r.Score += x[i] * b.Score
		r.Cost += x[i] * b.Cost
		r.LatencyMS += x[i] * b.LatencyMS
	}
	return r
}

// PRESS identity: remove the held-out example's contribution analytically.
// The same leverage h applies to every model and outcome for this prompt.
func (m *linear) leaveOut(x, L []float64, actual []Result) []Result {
	var h float64
	for i, a := range linalg.Solve(L, len(x), x) {
		h += x[i] * a
	}
	out := make([]Result, len(actual))
	for j, y := range actual {
		z := m.predict(x, j)
		out[j] = Result{(z.Score - h*y.Score) / (1 - h), (z.Cost - h*y.Cost) / (1 - h), (z.LatencyMS - h*y.LatencyMS) / (1 - h)}
	}
	return out
}

func (p *Profile) neighbors(hits []hit, k int) []Result {
	out := make([]Result, p.Arms)
	for _, h := range hits[:k] {
		for j, y := range p.values[h.idx] {
			out[j].Score += y.Score
			out[j].Cost += y.Cost
			out[j].LatencyMS += y.LatencyMS
		}
	}
	for j := range out {
		out[j] = out[j].divide(k)
	}
	return out
}

func (p *Profile) fit() {
	var tests []Component
	kmax := 0
	for _, k := range []int{1, 4, 16, 64, 256} {
		if k >= p.Rows {
			break
		}
		tests = append(tests, Component{K: k})
		kmax = k
	}
	if len(p.groups) > 1 {
		for _, k := range []int{1, 4, 16, 64} {
			if k <= kmax {
				tests = append(tests, Component{K: k, Group: true})
			}
		}
	}
	var lambdas []float64
	if p.Rows >= max(32, len(p.vecs[0])) && len(p.vecs[0]) <= 512 {
		lambdas = []float64{0.3, 3, 30}
		for _, l := range lambdas {
			tests = append(tests, Component{Lambda: l})
		}
	}
	var factors map[float64][]float64
	if len(lambdas) > 0 {
		p.models, factors = p.regress(lambdas)
	}
	n := min(p.Rows, 512)
	global := make([]Result, p.Arms)
	local := make([][]Result, len(tests))
	score, cost, latency := newFit(tests), newFit(tests), newFit(tests)
	for i := range n {
		skip := i * p.Rows / n
		actual := p.values[skip]
		for j, y := range actual {
			s := p.sums[j]
			global[j] = Result{s.Score - y.Score, s.Cost - y.Cost, s.LatencyMS - y.LatencyMS}.divide(p.Rows - 1)
		}
		hits := p.nearest(p.vecs[skip], kmax, skip)
		x := vector(p.vecs[skip])
		for j, v := range tests {
			switch {
			case v.Lambda > 0:
				local[j] = p.models[v.Lambda].leaveOut(x, factors[v.Lambda], actual)
			case v.Group:
				local[j] = p.groupMean(hits[:v.K], skip)
			default:
				local[j] = p.neighbors(hits, v.K)
			}
		}
		for j, y := range actual {
			for k, v := range local {
				score.x[k] = v[j].Score - global[j].Score
				cost.x[k] = v[j].Cost - global[j].Cost
				latency.x[k] = v[j].LatencyMS - global[j].LatencyMS
			}
			score.add(y.Score - global[j].Score)
			cost.add(y.Cost - global[j].Cost)
			latency.add(y.LatencyMS - global[j].LatencyMS)
		}
		score.center(p.Arms)
	}
	p.Score, p.Cost = score.best(), cost.best()
	if p.sums[0].LatencyMS > 0 {
		fit := latency.best()
		p.Latency = &fit
	}
	for l := range p.models {
		used := false
		for _, c := range p.components() {
			if c.Lambda == l {
				used = true
			}
		}
		if !used {
			delete(p.models, l)
		}
	}
}

func (p *Profile) components() []Component {
	var out []Component
	for _, f := range []*Fit{&p.Score, &p.Cost, p.Latency} {
		if f == nil {
			continue
		}
		out = append(out, f.Component)
		if f.Secondary != nil {
			out = append(out, *f.Secondary)
		}
	}
	return out
}

func (p *Profile) Estimate(v []float32, text string) *Estimates {
	v = withStructure(v, text)
	out := &Estimates{Summary: p.Summary, Results: p.Means()}
	if len(v) != len(p.vecs[0]) || embed.Dot(v, v) == 0 {
		return out
	}
	var k int
	for _, c := range p.components() {
		k = max(k, c.K)
	}
	var hits []hit
	if k > 0 {
		hits = p.nearest(v, k, -1)
		out.Similarity = math.Min(1, float64(hits[0].sim))
	}
	x := vector(v)
	for target, f := range []*Fit{&p.Score, &p.Cost, p.Latency} {
		if f == nil {
			continue
		}
		for _, fit := range []*Component{&f.Component, f.Secondary} {
			if fit == nil || fit.Weight == 0 {
				continue
			}
			var local []Result
			switch {
			case fit.Group:
				local = p.groupMean(hits[:fit.K], -1)
			case fit.K > 0:
				local = p.neighbors(hits, fit.K)
			default:
				local = make([]Result, p.Arms)
				for j := range local {
					local[j] = p.models[fit.Lambda].predict(x, j)
				}
			}
			for j, a := range p.arms {
				y := out.Results[a]
				g := p.sums[j].divide(p.Rows)
				switch target {
				case 0:
					y.Score += fit.Weight * (local[j].Score - g.Score)
				case 1:
					y.Cost += fit.Weight * (local[j].Cost - g.Cost)
				case 2:
					y.LatencyMS += fit.Weight * (local[j].LatencyMS - g.LatencyMS)
				}
				out.Results[a] = y
			}
		}
	}
	for j, a := range p.arms {
		y := out.Results[a]
		y.Score = min(1, max(0, y.Score))
		if y.Cost < 0 {
			y.Cost = p.sums[j].Cost / float64(p.Rows)
		}
		if y.LatencyMS <= 0 {
			y.LatencyMS = p.sums[j].LatencyMS / float64(p.Rows)
		}
		out.Results[a] = y
	}
	return out
}
