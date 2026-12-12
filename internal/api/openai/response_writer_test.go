package openai

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/desenyon/modelrouter/internal/canon"
)

func TestResponseTerminalEvents(t *testing.T) {
	for _, tc := range []struct{ reason, terminal, detail string }{
		{"length", "incomplete", "max_output_tokens"},
		{"content_filter", "incomplete", "content_filter"},
		{"error", "failed", "provider disconnected"},
		{"stop", "completed", "refusal.done"},
	} {
		t.Run(tc.reason, func(t *testing.T) {
			w := httptest.NewRecorder()
			s := NewWriter(w, &canon.Request{Responses: true}, "abc", "model")
			if err := s.Event(canon.Event{Kind: canon.EvRefusal, Text: "Sorry"}); err != nil {
				t.Fatal(err)
			}
			if err := s.Event(canon.Event{Kind: canon.EvFinish, FinishReason: tc.reason}); err != nil {
				t.Fatal(err)
			}
			var err error
			if tc.reason == "error" {
				err = s.Error(tc.detail, "upstream_error")
			} else {
				err = s.Close()
			}
			b := w.Body.String()
			if err != nil || !strings.Contains(b, "event: response."+tc.terminal+"\n") || !strings.Contains(b, tc.detail) || strings.Contains(b, "[DONE]") {
				t.Fatalf("%v %s", err, b)
			}
		})
	}
}

func TestResponsePreview(t *testing.T) {
	input := `{"model":"auto","instructions":"do this","max_output_tokens":500,"reasoning":{"effort":"high"},"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/photo.png"},{"type":"input_text","text":"describe it"}]},{"type":"function_call","call_id":"a","name":"lookup","arguments":"{}"},{"type":"function_call","call_id":"b","name":"lookup","arguments":"{}"},{"type":"function_call_output","call_id":"a","output":"ok"},{"type":"function_call_output","call_id":"b","output":"ok"}]}`
	r, err := DecodePreview(strings.NewReader(input))
	if err != nil {
		t.Fatal(err)
	}
	if !r.Responses || !r.MaxTokensInclusive || r.MaxTokens != 500 || r.ReasoningEffort != "high" || len(r.Messages) != 5 || len(r.Messages[2].ToolCalls) != 2 || r.Messages[4].ToolCallID != "b" {
		t.Fatalf("lost request details %+v", r)
	}
}
