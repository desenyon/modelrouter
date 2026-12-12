package gateway

import (
	"strings"
	"testing"
	"time"

	"github.com/desenyon/modelrouter/internal/config"
)

func TestAdmissionConcurrencyAndRefill(t *testing.T) {
	var a admission
	d := config.DispatchConfig{MaxInFlight: 2, MaxPerClient: 1, RequestsPerMinute: 2}
	now := time.Unix(100, 0)
	try := func(id, want string, seconds int) {
		t.Helper()
		got, retry := a.acquire(id, d, now)
		if got != want || retry != seconds {
			t.Fatalf("%s: got %q retry %d, want %q retry %d", id, got, retry, want, seconds)
		}
	}
	try("a", "", 0)
	try("a", "client_concurrency", 1)
	try("b", "", 0)
	try("c", "global_concurrency", 1)
	a.release("a")
	try("a", "", 0)
	a.release("a")
	try("a", "client_rate", 30)
	now = now.Add(29 * time.Second)
	try("a", "client_rate", 1)
	now = now.Add(time.Second)
	try("a", "", 0)
	a.release("a")
	a.release("b")
	if a.count() != 0 {
		t.Fatal("permit leaked")
	}
}

func TestAdmissionAcrossProtocols(t *testing.T) {
	s, p := offlineServer(t)
	s.cfg.APIKeys = []string{"a", "b"}
	s.cfg.Dispatch.RequestsPerMinute = 1
	a := map[string]string{"Authorization": "Bearer a"}
	b := map[string]string{"Authorization": "Bearer b"}
	const body = `{"input":"hi","model":"gpt-6-luna"}`
	if w := request(s, "/v1/responses", body, nil); w.Code != 401 {
		t.Fatal(w.Code)
	}
	if w := request(s, "/v1/route", body, a); w.Code != 200 {
		t.Fatal(w.Body.String())
	}
	if w := request(s, "/v1/responses", body, a); w.Code != 429 || w.Header().Get("Retry-After") == "" || p.calls.Load() != 0 {
		t.Fatal(w.Body.String())
	}
	if w := request(s, "/responses", body, b); w.Code != 200 || p.calls.Load() != 1 {
		t.Fatal(w.Body.String())
	}
	if s.admission.count() != 0 {
		t.Fatal("permit leaked")
	}
}

func TestCatalogOnly(t *testing.T) {
	s, p := offlineServer(t)
	s.Router.CatalogOnly = true
	w := request(s, "/v1/responses", `{"input":"hi","model":"gpt-unlisted"}`, nil)
	if w.Code != 400 || !strings.Contains(w.Body.String(), "catalog_only") || p.calls.Load() != 0 {
		t.Fatal(w.Body.String())
	}
}
