package outcome

// Fit at most two local predictors plus the global mean. Collect cross
// products only. The workspace size is independent of the number of prompts.
type fitStats struct {
	candidates []Component
	x, xy, sum []float64
	xx         [][]float64
	total      float64
}

func newFit(c []Component) *fitStats {
	n := len(c)
	s := &fitStats{candidates: c, x: make([]float64, n), xy: make([]float64, n), sum: make([]float64, n), xx: make([][]float64, n)}
	for i := range c {
		s.xx[i] = make([]float64, i+1)
	}
	return s
}

func (s *fitStats) add(y float64) {
	for i, a := range s.x {
		s.xy[i] += a * y
		s.sum[i] += a
		for j := range s.xx[i] {
			s.xx[i][j] += a * s.x[j]
		}
	}
	s.total += y
}

// Remove the common difficulty of this prompt from the score loss.
func (s *fitStats) center(n int) {
	for i, a := range s.sum {
		s.xy[i] -= a * s.total / float64(n)
		for j := range s.xx[i] {
			s.xx[i][j] -= a * s.sum[j] / float64(n)
		}
	}
	clear(s.sum)
	s.total = 0
}

// Minimize squared error over the triangle u,v >= 0 and u+v <= 1.
// The optimum lies on one of the three edges or at the unconstrained solve.
func (s *fitStats) best() Fit {
	var out Fit
	var gain float64
	for i, c := range s.candidates {
		a, d := s.xx[i][i], s.xy[i]
		if a <= 1e-18 {
			continue
		}
		w := max(0, min(1, d/a))
		if g := 2*w*d - w*w*a; g > gain {
			c.Weight = w
			out, gain = Fit{Component: c}, g
		}
		for j := 0; j < i; j++ {
			b, h, e := s.xx[j][j], s.xx[i][j], s.xy[j]
			consider := func(u, v float64) {
				if u <= 0 || v <= 0 || u+v > 1 {
					return
				}
				g := 2*(u*d+v*e) - u*u*a - v*v*b - 2*u*v*h
				if g <= gain+1e-12*gain {
					return
				}
				first, second := c, s.candidates[j]
				first.Weight, second.Weight = u, v
				if u < v {
					first, second = second, first
				}
				out, gain = Fit{Component: first, Secondary: &second}, g
			}
			if det := a*b - h*h; det > 1e-12*a*b {
				consider((b*d-h*e)/det, (a*e-h*d)/det)
			}
			if z := a + b - 2*h; z > 1e-18 {
				u := (d - e + b - h) / z
				consider(u, 1-u)
			}
		}
	}
	return out
}
