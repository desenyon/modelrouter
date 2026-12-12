package outcome

import (
	"math"
	"strings"
	"unicode"

	"github.com/desenyon/modelrouter/internal/embed"
)

// Structural features distinguish similar-looking tasks with different answer
// formats, and give the cost model information about input length. No task
// IDs, ground truth, output lengths or provider-specific tokenizers are used.
func withStructure(v []float32, text string) []float32 {
	if embed.Dot(v, v) == 0 {
		return make([]float32, len(v)+10)
	}
	var digits, symbols, letters, spaces, options int
	for _, r := range text {
		switch {
		case unicode.IsDigit(r):
			digits++
		case unicode.IsLetter(r):
			letters++
		case unicode.IsSpace(r):
			spaces++
		default:
			symbols++
		}
	}
	for line := range strings.Lines(text) {
		line = strings.TrimSpace(line)
		if len(line) >= 3 && line[0] == '(' {
			line = line[1:]
		}
		if len(line) >= 2 && line[0] >= 'A' && line[0] <= 'Z' && strings.ContainsRune(").:", rune(line[1])) {
			options++
		}
	}
	n := float64(max(1, digits+symbols+letters+spaces))
	x := make([]float32, len(v), len(v)+10)
	copy(x, v)
	for _, f := range []float64{
		(math.Log1p(n) - 6) * 0.1,
		math.Log1p(float64(strings.Count(text, "\n"))) * 0.1,
		math.Sqrt(float64(digits)/n) * 0.5,
		math.Sqrt(float64(symbols)/n) * 0.5,
		math.Sqrt(float64(spaces)/n) * 0.5,
		float64(min(options, 12)) * .05,
		float64(min(strings.Count(text, "?"), 4)) * .05,
		float64(min(strings.Count(text, "```"), 2)) * .1,
		float64(min(strings.Count(text, "\\"), 5)) * .04,
		float64(min(strings.Count(text, "    "), 5)) * .04,
	} {
		x = append(x, float32(f))
	}
	embed.Normalize(x)
	return x
}
