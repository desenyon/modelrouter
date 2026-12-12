package outcome

import (
	"strings"
	"testing"

	"github.com/desenyon/modelrouter/internal/catalog"
	"github.com/desenyon/modelrouter/internal/embed"
)

type topics struct{}

func (topics) Dim() int     { return 2 }
func (topics) Name() string { return "test" }
func (topics) EncodeInto(text string, v []float32) int {
	if strings.HasPrefix(text, "code") {
		v[0] = 1
	} else {
		v[1] = 1
	}
	return 1
}
func (e topics) EncodeStats(text string, v []float32) embed.Stats {
	return embed.Stats{Tokens: e.EncodeInto(text, v)}
}

const row = `{"prompt":"code A","results":[{"model":"openai/gpt-6-luna","effort":"low","score":1,"cost_usd":0.001},{"model":"openai/gpt-6-luna","effort":"high","score":0,"cost_usd":0.002}]}`

func TestRejectInvalidProfiles(t *testing.T) {
	cat, _ := catalog.New(catalog.Builtin())
	for _, bad := range []string{
		"", row + " {}", row + "\n" + strings.Replace(row, "code A", " CODE  a ", 1),
		strings.Replace(row, `"score":1`, `"score":null`, 1),
		strings.Replace(row, `"score":1`, `"score":1.1`, 1),
		strings.Replace(row, `,"cost_usd":0.001`, "", 1),
		strings.Replace(row, `"cost_usd":0.001`, `"cost_usd":-1`, 1),
		strings.Replace(row, "low", "high", 1), strings.Replace(row, "low", "other", 1), strings.Replace(row, "openai/", "", 1),
		row + "\n" + strings.NewReplacer("code A", "new prompt", "low", "medium").Replace(row),
	} {
		if _, err := Read(strings.NewReader(bad), cat); err == nil {
			t.Errorf("accepted invalid row %s", bad)
		}
	}
}

func TestRetrievalAndShrinkage(t *testing.T) {
	cat, _ := catalog.New(catalog.Builtin())
	alt := strings.NewReplacer("code A", "story A", `"score":1`, `"score":0`, `"score":0`, `"score":1`).Replace(row)
	raw := strings.Join([]string{row, alt, strings.Replace(row, "code A", "code B", 1), strings.Replace(alt, "story A", "story B", 1)}, "\n")
	rows, err := Read(strings.NewReader(raw), cat)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Train(rows, topics{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Score.K != 1 || p.Score.Weight < .99 || p.Cost.Weight != 0 {
		t.Fatalf("fit %+v", p.Summary)
	}
	low := Arm{"openai/gpt-6-luna", "low"}
	if p.Estimate([]float32{1, 0}, "code X").Results[low].Score < .99 || p.Estimate([]float32{0, 1}, "story X").Results[low].Score > .01 {
		t.Fatal("ignored prompt")
	}
	if p.Estimate([]float32{0, 0}, "").Results[low].Score != .5 {
		t.Fatal("no-token request should use means")
	}
}
