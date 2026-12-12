package eval

import (
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/desenyon/modelrouter/internal/canon"
	"github.com/desenyon/modelrouter/internal/catalog"
	"github.com/desenyon/modelrouter/internal/features"
	"github.com/desenyon/modelrouter/internal/optimize"
	"github.com/desenyon/modelrouter/internal/outcome"
	"github.com/desenyon/modelrouter/internal/predict"
)

// Point is a measured result, averaged over identical held-out prompts.
type Point struct {
	Policy    string  `json:"policy"`
	Score     float64 `json:"mean_score"`
	Cost      float64 `json:"mean_cost_usd"`
	LatencyMS float64 `json:"mean_latency_ms,omitempty"`
}

func (p *Point) add(r outcome.Result) {
	p.Score += r.Score
	p.Cost += r.Cost
	p.LatencyMS += r.LatencyMS
}
func (p *Point) scale(n int) {
	p.Score /= float64(n)
	p.Cost /= float64(n)
	p.LatencyMS /= float64(n)
}

type ReplayReport struct {
	Mode       optimize.Mode   `json:"mode"`
	N          int             `json:"test_rows"`
	Profile    outcome.Summary `json:"profile"`
	Global     Point           `json:"without_retrieval"`
	Routed     Point           `json:"router"`
	Mix        map[string]int  `json:"selections"`
	ScoreRMSE  float64         `json:"selected_score_rmse"`
	CostMAE    float64         `json:"selected_cost_mae_usd"`
	Fixed      []Point         `json:"fixed"`
	Oracle     Point           `json:"oracle"`
	Matched    *Point          `json:"matched_budget,omitempty"`
	Delta      *float64        `json:"score_delta,omitempty"`
	Bootstrap  *Interval       `json:"paired_bootstrap,omitempty"`
	P95        float64         `json:"selected_p95_latency_ms,omitempty"`
	LatencyMAE *float64        `json:"selected_latency_mae_ms,omitempty"`
}

// Replay scores only the first choice, with cold sessions, no exploration,
// and no provider calls. Test outcomes are looked up after planning.
func Replay(cat *catalog.Catalog, p *predict.Predictor, profile *outcome.Profile, rows []outcome.Row, mode optimize.Mode, obj optimize.Objective) (ReplayReport, error) {
	return replay(cat, p, profile, rows, mode, obj, nil)
}

// ReplayModes reuses the prompt predictions across objectives. No label
// enters the cached predictions. Routing decisions remain independent.
func ReplayModes(cat *catalog.Catalog, p *predict.Predictor, profile *outcome.Profile, rows []outcome.Row, modes []optimize.Mode, objectives map[optimize.Mode]optimize.Objective) ([]ReplayReport, error) {
	var inputs []optimize.Input
	if len(modes) > 1 {
		inputs = make([]optimize.Input, len(rows))
	}
	var reports []ReplayReport
	for _, m := range modes {
		rep, err := replay(cat, p, profile, rows, m, objectives[m], inputs)
		if err != nil {
			return nil, err
		}
		reports = append(reports, rep)
	}
	return reports, nil
}

func replay(cat *catalog.Catalog, p *predict.Predictor, profile *outcome.Profile, rows []outcome.Row, mode optimize.Mode, obj optimize.Objective, inputs []optimize.Input) (ReplayReport, error) {
	rep := ReplayReport{Mode: mode, N: len(rows), Profile: profile.Summary, Mix: map[string]int{}, Routed: Point{Policy: "router"}, Oracle: Point{Policy: "oracle"}}
	if len(rows) == 0 || !outcome.SameArms(rows[0].Results, profile.Means()) {
		return rep, fmt.Errorf("test set must cover exactly the training arms")
	}
	rep.Global.Policy = "without retrieval"
	global := &outcome.Estimates{Summary: profile.Summary, Results: profile.Means()}
	fixed := map[outcome.Arm]*Point{}
	now := time.Now()
	selected := make([]outcome.Result, 0, len(rows))
	var times []float64
	var latencyErr float64
	for _, r := range rows[0].Results {
		if (r.LatencyMS > 0) != (profile.Latency != nil) {
			return rep, fmt.Errorf("training and test must have matching latency coverage")
		}
	}
	for i, row := range rows {
		if profile.Contains(row.Prompt) {
			return rep, fmt.Errorf("test prompt %d also appears in training", i+1)
		}
		var in optimize.Input
		if inputs != nil {
			in = inputs[i]
		}
		if in.Req == nil {
			req := &canon.Request{Model: "auto", Messages: []canon.Message{{Role: canon.RoleUser, Parts: []canon.Part{{Type: canon.PartText, Text: row.Prompt}}}}}
			f := features.Extract(req)
			pr, vec, _ := p.Predict(req, f)
			in = optimize.Input{Req: req, Feat: f, Pred: pr, Outcomes: profile.Estimate(vec, req.LastUserText())}
			if inputs != nil {
				inputs[i] = in
			}
		}
		in.Mode, in.Obj = mode, obj
		plan, err := optimize.Optimize(cat, in, optimize.Env{Now: now})
		if err != nil {
			return rep, fmt.Errorf("test prompt %d: %w", i+1, err)
		}
		if len(plan.Table) != len(row.Results) {
			return rep, fmt.Errorf("test prompt %d: some measured arms are ineligible, check context limits", i+1)
		}
		in.Outcomes = global
		base, err := optimize.Optimize(cat, in, optimize.Env{Now: now})
		if err != nil {
			return rep, err
		}
		rep.Global.add(row.Results[outcome.Arm{Model: base.Chosen.ModelID, Effort: base.Chosen.Effort}])
		c := plan.Chosen
		a := outcome.Arm{Model: c.ModelID, Effort: c.Effort}
		y, ok := row.Results[a]
		if !ok {
			return rep, fmt.Errorf("missing result for %s", a)
		}
		rep.Mix[a.String()]++
		rep.Routed.add(y)
		selected = append(selected, y)
		if y.LatencyMS > 0 {
			times = append(times, y.LatencyMS)
			latencyErr += math.Abs(y.LatencyMS - c.LatencyMs)
		}
		rep.ScoreRMSE += (y.Score - c.P) * (y.Score - c.P)
		rep.CostMAE += math.Abs(y.Cost - c.CostUSD)
		best := y
		for arm, r := range row.Results {
			if fixed[arm] == nil {
				fixed[arm] = &Point{Policy: arm.String()}
			}
			fixed[arm].add(r)
			if r.Score > best.Score || (r.Score == best.Score && (r.Cost < best.Cost || r.Cost == best.Cost && r.LatencyMS < best.LatencyMS)) {
				best = r
			}
		}
		rep.Oracle.add(best)
	}
	if len(times) > 0 {
		slices.Sort(times)
		rep.P95 = times[int(math.Ceil(0.95*float64(len(times))))-1]
		rep.LatencyMAE = new(latencyErr / float64(rep.N))
	}
	rep.Routed.scale(rep.N)
	rep.Global.scale(rep.N)
	rep.Oracle.scale(rep.N)
	rep.ScoreRMSE = math.Sqrt(rep.ScoreRMSE / float64(rep.N))
	rep.CostMAE /= float64(rep.N)
	for _, p := range fixed {
		p.scale(rep.N)
		rep.Fixed = append(rep.Fixed, *p)
	}
	slices.SortFunc(rep.Fixed, func(a, b Point) int {
		if a.Cost < b.Cost {
			return -1
		}
		if a.Cost > b.Cost {
			return 1
		}
		return strings.Compare(a.Policy, b.Policy)
	})
	rep.Matched = matched(rep.Fixed, rep.Routed.Cost)
	if rep.Matched != nil {
		rep.Delta = new(rep.Routed.Score - rep.Matched.Score)
		if len(rows) > 1 {
			rep.Bootstrap = bootstrap(rows, selected)
		}
	}
	return rep, nil
}

// Under a mean spend cap the best query-independent randomized policy
// needs at most two arms. This hindsight comparator sees all test means.
func matched(fixed []Point, budget float64) *Point {
	var best *Point
	consider := func(p Point) {
		if best == nil || p.Score > best.Score || (p.Score == best.Score && p.Cost < best.Cost) {
			best = &p
		}
	}
	for _, a := range fixed {
		if a.Cost > budget {
			continue
		}
		consider(a)
		for _, b := range fixed {
			if b.Cost <= budget || b.Score <= a.Score {
				continue
			}
			w := (budget - a.Cost) / (b.Cost - a.Cost)
			consider(Point{Policy: fmt.Sprintf("%.2f%% %s + %.2f%% %s", 100*(1-w), a.Policy, 100*w, b.Policy), Score: a.Score + w*(b.Score-a.Score), Cost: budget, LatencyMS: a.LatencyMS + w*(b.LatencyMS-a.LatencyMS)})
		}
	}
	return best
}

func PrintReplay(w io.Writer, r ReplayReport) {
	fmt.Fprintf(w, "%s   %d training prompts   %d test prompts   %d arms\n", r.Mode, r.Profile.Rows, r.N, r.Profile.Arms)
	fmt.Fprintf(w, "  router       %.4f score   $%.6f/request   %d arms selected\n", r.Routed.Score, r.Routed.Cost, len(r.Mix))
	fmt.Fprintf(w, "  no retrieval %.4f score   $%.6f/request\n", r.Global.Score, r.Global.Cost)
	if r.Matched != nil {
		fmt.Fprintf(w, "  fixed/mix    %.4f score   $%.6f/request   %s\n", r.Matched.Score, r.Matched.Cost, r.Matched.Policy)
		fmt.Fprintf(w, "  score delta  %+.4f at router's budget\n", *r.Delta)
		if ci := r.Bootstrap; ci != nil {
			fmt.Fprintf(w, "  paired 95%%   [%+.4f, %+.4f]   %d/%d feasible resamples\n", ci.Low, ci.High, ci.Feasible, ci.Draws)
		}
	} else {
		fmt.Fprintln(w, "  below the cost of every fixed arm")
	}
	if r.LatencyMAE != nil {
		fmt.Fprintf(w, "  latency      %.1f ms mean   %.1f ms p95   %.1f ms MAE\n", r.Routed.LatencyMS, r.P95, *r.LatencyMAE)
	}
	fmt.Fprintf(w, "  oracle       %.4f score   $%.6f/request   best score in hindsight\n", r.Oracle.Score, r.Oracle.Cost)
	fmt.Fprintf(w, "  prediction   %.4f score RMSE   $%.6f cost MAE\n", r.ScoreRMSE, r.CostMAE)
	for _, p := range r.Fixed {
		if n := r.Mix[p.Policy]; n > 0 {
			fmt.Fprintf(w, "  %4d/%d   %s\n", n, r.N, p.Policy)
		}
	}
}
