package outcome

import (
	"math"
	"strings"
	"testing"

	"github.com/desenyon/modelrouter/internal/catalog"
)

func TestLeaveOutMatchesRefit(t *testing.T) {
	p := Profile{Summary: Summary{Arms: 1}}
	for i := range 40 {
		p.vecs = append(p.vecs, []float32{float32(i) / 10, float32(i % 5)})
		p.values = append(p.values, []Result{{float64(i) / 40, float64(i%7) / 1000, 100 + float64(i%4)*50}})
	}
	for _, l := range []float64{0.3, 3, 30} {
		full, factors := p.regress([]float64{l})
		for skip := range p.vecs {
			q := Profile{Summary: Summary{Arms: 1}}
			for i := range p.vecs {
				if i != skip {
					q.vecs = append(q.vecs, p.vecs[i])
					q.values = append(q.values, p.values[i])
				}
			}
			refit, _ := q.regress([]float64{l})
			x := vector(p.vecs[skip])
			want := refit[l].predict(x, 0)
			got := full[l].leaveOut(x, factors[l], p.values[skip])[0]
			if math.Abs(want.Score-got.Score) > 1e-9 || math.Abs(want.Cost-got.Cost) > 1e-9 || math.Abs(want.LatencyMS-got.LatencyMS) > 1e-9 {
				t.Fatalf("skip=%d lambda=%g refit=%+v shortcut=%+v", skip, l, want, got)
			}
		}
	}
}

func TestConstrainedBlend(t *testing.T) {
	for _, tc := range []struct{ a, b, w, z float64 }{{.6, .3, .6, .3}, {.9, .7, .6, .4}, {-1, 2, 1, 0}, {-1, -2, 0, 0}} {
		s := newFit([]Component{{K: 1}, {K: 4}})
		s.x[0] = 1
		s.add(tc.a)
		s.x[0] = 0
		s.x[1] = 1
		s.add(tc.b)
		f := s.best()
		var second float64
		if f.Secondary != nil {
			second = f.Secondary.Weight
		}
		if math.Abs(f.Weight-tc.w) > 1e-10 || math.Abs(second-tc.z) > 1e-10 {
			t.Fatalf("%+v got %s", tc, f)
		}
	}
}
func TestGroupMeanExcludesSelf(t *testing.T) {
	p := Profile{Summary: Summary{Arms: 1}, values: [][]Result{{{1, 1, 100}}, {{0, 2, 200}}, {{1, 3, 300}}}}
	p.indexGroups([]Row{{Group: "a"}, {Group: "b"}, {Group: "a"}})
	got := p.groupMean([]hit{{idx: 2}, {idx: 1}}, 0)
	if got[0] != p.values[2][0] {
		t.Fatal(got)
	}
}

func TestMeasuredLatency(t *testing.T) {
	cat, _ := catalog.New(catalog.Builtin())
	input := strings.ReplaceAll(row, `"cost_usd"`, `"latency_ms":123,"cost_usd"`)
	for _, bad := range []string{strings.Replace(input, ":123", ":0", 1), strings.Replace(input, ":123", ":null", 1), input + "\n" + strings.Replace(row, "code A", "story A", 1)} {
		if _, err := Read(strings.NewReader(bad), cat); err == nil {
			t.Fatal("accepted malformed latency")
		}
	}
	rows, err := Read(strings.NewReader(input+"\n"+strings.Replace(input, "code A", "story A", 1)), cat)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Train(rows, topics{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Latency == nil || p.Estimate([]float32{0, 1}, "new").Results[Arm{"openai/gpt-6-luna", "low"}].LatencyMS != 123 {
		t.Fatal("lost latency")
	}
}
