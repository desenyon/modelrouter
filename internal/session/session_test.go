package session

import (
	"strings"
	"testing"

	"github.com/desenyon/modelrouter/internal/canon"
)

func TestTurnAndClientIdentity(t *testing.T) {
	r := &canon.Request{Messages: []canon.Message{{Role: "user", Parts: []canon.Part{{Type: "image", Data: strings.Repeat("a", 100)}}}}}
	first := Key(r)
	full, _ := Fingerprints(r)
	r.Messages = append(r.Messages, canon.Message{Role: "assistant"}, canon.Message{Role: "user"})
	if _, prev := Fingerprints(r); prev != full || Key(r) != first || first == "" {
		t.Fatal("lost initial turn")
	}
	r.Messages[0].Parts[0].Data += "more"
	if _, prev := Fingerprints(r); prev == full || Key(r) == first {
		t.Fatal("ignored attachment suffix")
	}
	r.Router.SessionID = "private"
	k := Key(r)
	if strings.Contains(k, "private") {
		t.Fatal("raw session sent upstream")
	}
	r.Client = "1/"
	if Key(r) == k {
		t.Fatal("same session across clients")
	}
}
