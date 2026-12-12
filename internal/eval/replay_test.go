package eval

import (
	"math"
	"strings"
	"testing"

	"github.com/desenyon/modelrouter/internal/catalog"
	"github.com/desenyon/modelrouter/internal/optimize"
	"github.com/desenyon/modelrouter/internal/outcome"
	"github.com/desenyon/modelrouter/internal/predict"
)

func TestMatchedBudget(t *testing.T) {
	points := []Point{{"small", .5, .1, 100}, {"medium", .6, .2, 200}, {"large", .9, .3, 300}, {"expensive", .8, .4, 400}}
	if matched(points, .09) != nil {
		t.Fatal("no arm fits")
	}
	if m := matched(points, .2); math.Abs(m.Score-.7) > 1e-9 || m.Cost != .2 {
		t.Fatalf("wrong mix: %+v", m)
	}
	if m := matched(points, .5); m.Policy != "large" {
		t.Fatalf("picked dominated arm: %+v", m)
	}
}

func TestReplayUsesHeldOutCostsAndRejectsLeakage(t *testing.T) {
	em := loadModel(t)
	p, err := predict.New(em, predict.DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	cat, _ := catalog.New(catalog.Builtin())
	a, b := outcome.Arm{Model: "openai/gpt-6-luna", Effort: "low"}, outcome.Arm{Model: "openai/gpt-6-luna", Effort: "high"}
	train := map[outcome.Arm]outcome.Result{a: {Score: 1, Cost: .001}, b: {Score: 0, Cost: .005}}
	profile, err := outcome.Train([]outcome.Row{{Prompt: "write code", Results: train}, {Prompt: "tell story", Results: train}}, em)
	if err != nil {
		t.Fatal(err)
	}
	test := []outcome.Row{{Prompt: "another prompt", Results: map[outcome.Arm]outcome.Result{a: {Score: 0, Cost: .002}, b: {Score: 1, Cost: .001}}}}
	run := func() (ReplayReport, error) {
		return Replay(cat, p, profile, test, optimize.ModeBalance, optimize.DefaultObjectives()[optimize.ModeBalance])
	}
	r, err := run()
	if err != nil {
		t.Fatal(err)
	}
	if r.Routed.Cost != .002 || r.Routed.Score != 0 || r.Oracle.Score != 1 || *r.Delta != -1 || r.Mix[a.String()] != 1 {
		t.Fatalf("unexpected report: %+v", r)
	}
	test[0].Prompt = " Write   CODE "
	if _, err := run(); err == nil || !strings.Contains(err.Error(), "training") {
		t.Fatalf("expected overlap error, got %v", err)
	}
}

func TestPairedBootstrap(t *testing.T) {
	a, b := outcome.Arm{Model: "a"}, outcome.Arm{Model: "b"}
	var rows []outcome.Row
	var selected []outcome.Result
	for i := range 100 {
		x := outcome.Result{Score: float64(i % 2), Cost: .1}
		y := outcome.Result{Score: 1 - x.Score, Cost: .1}
		rows = append(rows, outcome.Row{Results: map[outcome.Arm]outcome.Result{a: x, b: y}})
		selected = append(selected, outcome.Result{Score: 1, Cost: .1})
	}
	ci := bootstrap(rows, selected)
	if ci.Feasible != ci.Draws || ci.Low < .30 || ci.High > .50001 || *ci != *bootstrap(rows, selected) {
		t.Fatal(ci)
	}
}
