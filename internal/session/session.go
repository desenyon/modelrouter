// Package session tracks conversation affinity: which model served the last
// turn of a conversation and how much of its prompt is likely warm in the
// provider's prompt cache. The optimizer prices cached input accordingly,
// which makes stickiness an emergent cost decision rather than a rule.
package session

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"time"

	"github.com/desenyon/modelrouter/internal/canon"
	"github.com/desenyon/modelrouter/internal/lru"
)

// State is what the router remembers about a conversation.
type State struct {
	ModelID     string
	Provider    string
	TierRank    int
	InputTokens int
	Fingerprint string
	At          time.Time
	Turns       int
}

// Store keeps conversation state.
type Store struct {
	c *lru.Cache[string, State]
}

// New builds a store retaining up to n conversations for ttl.
func New(n int, ttl time.Duration) *Store {
	return &Store{c: lru.New[string, State](n, 0, ttl)}
}

// Get returns the state for key.
func (s *Store) Get(key string) (State, bool) {
	if key == "" {
		return State{}, false
	}
	return s.c.Get(key)
}

// Put records the model that served a turn.
func (s *Store) Put(key string, st State) {
	if key != "" {
		s.c.Put(key, st, 1)
	}
}

// Key hashes even explicit ids since this key can be forwarded upstream.
// Remember the initial turn so that its first follow-up can use affinity.
func Key(req *canon.Request) string {
	h := sha256.New()
	enc := json.NewEncoder(h)
	_ = enc.Encode([]string{req.Client, req.User, req.Router.SessionID})
	if req.Router.SessionID == "" {
		_ = enc.Encode(req.Tools)
		for _, m := range req.Messages {
			_ = enc.Encode(m)
			if m.Role == canon.RoleUser {
				return "h:" + hex.EncodeToString(h.Sum(nil)[:16])
			}
		}
		return ""
	}
	return "s:" + hex.EncodeToString(h.Sum(nil)[:16])
}

// Fingerprints hashes full canonical messages, including attachments and tool
// schemas. A previous fingerprint matches the request before the last reply.
func Fingerprints(req *canon.Request) (full, prev string) {
	last := -1
	for i, m := range req.Messages {
		if m.Role == canon.RoleAssistant {
			last = i
		}
	}
	h := sha256.New()
	enc := json.NewEncoder(h)
	_ = enc.Encode([]string{req.Client, req.User, req.Router.SessionID})
	_ = enc.Encode(req.Tools)
	_ = enc.Encode(req.ResponseFormat)
	for i, m := range req.Messages {
		if i == last {
			prev = hex.EncodeToString(h.Sum(nil)[:16])
		}
		_ = enc.Encode(m)
	}
	return hex.EncodeToString(h.Sum(nil)[:16]), prev
}
