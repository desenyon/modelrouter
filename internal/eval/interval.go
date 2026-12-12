package eval

import (
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/desenyon/modelrouter/internal/outcome"
)

type Interval struct {
	Draws    int     `json:"draws"`
	Feasible int     `json:"feasible"`
	Low      float64 `json:"lower_95"`
	High     float64 `json:"upper_95"`
}

// Resample whole prompts, preserving the correlation between the router
// and all arms. Refit the comparator at each resampled budget. The trained
// policy stays fixed, so intervals do not measure training uncertainty.
func bootstrap(rows []outcome.Row, selected []outcome.Result) *Interval {
	arms := make([]outcome.Arm, 0, len(rows[0].Results))
	for a := range rows[0].Results {
		arms = append(arms, a)
	}
	slices.SortFunc(arms, func(a, b outcome.Arm) int { return strings.Compare(a.String(), b.String()) })
	matrix := make([][]outcome.Result, len(rows))
	for i, r := range rows {
		for _, a := range arms {
			matrix[i] = append(matrix[i], r.Results[a])
		}
	}
	const draws = 500
	rng := rand.New(rand.NewPCG(42, 7))
	gaps := make([]float64, 0, draws)
	fixed := make([]Point, len(arms))
	for range draws {
		clear(fixed)
		var routed Point
		for range rows {
			i := rng.IntN(len(rows))
			routed.add(selected[i])
			for j, r := range matrix[i] {
				fixed[j].add(r)
			}
		}
		routed.scale(len(rows))
		for j := range fixed {
			fixed[j].scale(len(rows))
		}
		if best := matched(fixed, routed.Cost); best != nil {
			gaps = append(gaps, routed.Score-best.Score)
		}
	}
	if len(gaps) == 0 {
		return nil
	}
	slices.Sort(gaps)
	k := len(gaps) / 40
	return &Interval{Draws: draws, Feasible: len(gaps), Low: gaps[k], High: gaps[len(gaps)-1-k]}
}
