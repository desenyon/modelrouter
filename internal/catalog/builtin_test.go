package catalog

import (
	"math"
	"testing"
	"time"
)

func TestSnapshot(t *testing.T) {
	cat, err := New(Builtin())
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for _, test := range []struct {
		name, id              string
		input, output, cached float64
	}{
		{"haiku", "claude-haiku-5-5", .10, .50, .01},
		{"fable", "claude-fable-5-2", 8, 40, .20},
		{"sonnet", "claude-sonnet-5-5", 2, 10, .10},
		{"gpt-6.3-astra", "gpt-6.3-astra", 8, 40, .40},
		{"gpt-6.2-sol", "gpt-6.2-sol", 2, 10, .10},
		{"gpt-6.1-terra", "gpt-6.1-terra", 1, 5, .05},
		{"gemini-4-carbon", "gemini-4-carbon", 4, 20, .20},
		{"gemini-4-neon", "gemini-4-neon", 3, 15, .15},
		{"gemini-4-hydrogen", "gemini-4-hydrogen", 1.5, 7.5, .075},
		{"gemini-3.5-flash-lite", "gemini-3.5-flash-lite", .30, 2.5, .03},
	} {
		m, ok := cat.Lookup(test.name)
		if !ok || !m.Enabled || m.UpstreamID != test.id || !m.SupportsEffort(m.DefaultEffort) {
			t.Fatalf("invalid model %s", test.name)
		}
		p := m.PriceAt(now)
		if p.Input != test.input || p.Output != test.output || p.CachedIn != test.cached {
			t.Errorf("%s pricing %+v", m.ID, p)
		}
	}
	h, _ := cat.Lookup("haiku")
	if math.Abs(h.Price.Cost(100000, 0, 0, 1000)-.0105) > 1e-10 || math.Abs(h.Price.Cost(100001, 0, 0, 1000)-.0525005) > 1e-10 {
		t.Fatal("Haiku long context boundary")
	}
	for _, id := range []string{"claude-fable-5-1", "gpt-6-astra", "gpt-6.1-sol", "gemini-2.5-flash-lite"} {
		if m, ok := cat.Lookup(id); !ok || m.Enabled || m.UpstreamID != id {
			t.Errorf("preserve legacy pin %s", id)
		}
	}
}
