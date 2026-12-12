package gateway

import (
	"math"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/desenyon/modelrouter/internal/config"
)

// One entry per authenticated client index, or a single anonymous bucket.
// Admission precedes body decoding and is shared by both APIs and previews.
type admission struct {
	mu      sync.Mutex
	active  int
	clients map[string]*quota
}

type quota struct {
	active  int
	tokens  float64
	updated time.Time
}

func (a *admission) count() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.active
}

func (a *admission) acquire(id string, c config.DispatchConfig, now time.Time) (string, int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if c.MaxInFlight > 0 && a.active >= c.MaxInFlight {
		return "global_concurrency", 1
	}
	if a.clients == nil {
		a.clients = map[string]*quota{}
	}
	q := a.clients[id]
	capacity := float64(c.RequestsPerMinute)
	if q == nil {
		q = &quota{tokens: capacity, updated: now}
		a.clients[id] = q
	}
	if c.MaxPerClient > 0 && q.active >= c.MaxPerClient {
		return "client_concurrency", 1
	}
	if capacity > 0 {
		q.tokens = min(capacity, q.tokens+max(0, now.Sub(q.updated).Minutes())*capacity)
		q.updated = now
		if q.tokens < 1 {
			return "client_rate", max(1, int(math.Ceil((1-q.tokens)*60/capacity)))
		}
		q.tokens--
	}
	a.active++
	q.active++
	return "", 0
}

func (a *admission) release(id string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.clients[id].active--
	a.active--
}

func (s *Server) limit(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := client(r)
		if reason, retry := s.admission.acquire(id, s.cfg.Dispatch, time.Now()); reason != "" {
			s.m.rejected.Inc(reason)
			w.Header().Set("Retry-After", strconv.Itoa(retry))
			writeError(w, http.StatusTooManyRequests, "gateway limit reached: "+reason, "rate_limit_error")
			return
		}
		defer s.admission.release(id)
		next(w, r)
	}
}
