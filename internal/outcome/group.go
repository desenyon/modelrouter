package outcome

// Training labels can identify workflows, datasets or prompt families.
// Serving uses only a vote among training neighbors. Group names are dropped.
type group struct {
	count int
	sums  []Result
}

func (p *Profile) indexGroups(rows []Row) {
	if rows[0].Group == "" {
		return
	}
	ids := map[string]int{}
	for i, r := range rows {
		id, ok := ids[r.Group]
		if !ok {
			id = len(p.groups)
			ids[r.Group] = id
			p.groups = append(p.groups, group{sums: make([]Result, p.Arms)})
		}
		p.labels = append(p.labels, id)
		g := &p.groups[id]
		g.count++
		for j, y := range p.values[i] {
			g.sums[j].Score += y.Score
			g.sums[j].Cost += y.Cost
			g.sums[j].LatencyMS += y.LatencyMS
		}
	}
}

// Ties go to the group with the closest example. A validation row contributes
// neither a vote nor an outcome to its own estimate.
func (p *Profile) groupMean(hits []hit, skip int) []Result {
	votes := map[int]int{}
	for _, h := range hits {
		votes[p.labels[h.idx]]++
	}
	best := p.labels[hits[0].idx]
	for _, h := range hits {
		if id := p.labels[h.idx]; votes[id] > votes[best] {
			best = id
		}
	}
	g := p.groups[best]
	exclude := skip >= 0 && p.labels[skip] == best
	if exclude {
		g.count--
	}
	out := make([]Result, p.Arms)
	for j, r := range g.sums {
		if exclude {
			y := p.values[skip][j]
			r.Score -= y.Score
			r.Cost -= y.Cost
			r.LatencyMS -= y.LatencyMS
		}
		out[j] = r.divide(g.count)
	}
	return out
}
