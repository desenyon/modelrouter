package openai

import (
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"github.com/desenyon/modelrouter/internal/canon"
)

type EventWriter interface {
	Event(canon.Event) error
	Close() error
	Error(string, string) error
}

func NewWriter(w http.ResponseWriter, r *canon.Request, id, model string) EventWriter {
	if !r.Responses {
		return NewStreamWriter(w, "chatcmpl-"+id, model, r.StreamUsage)
	}
	return &responseWriter{w: w, id: id, model: model, created: time.Now().Unix()}
}

func EncodeCompletion(r *canon.Request, id, model string, resp canon.Response, extra map[string]any) ([]byte, error) {
	if !r.Responses {
		return Encode("chatcmpl-"+id, model, resp, extra)
	}
	s := responseWriter{id: id, model: model, created: time.Now().Unix()}
	for _, ev := range resp.Events() {
		if err := s.Event(ev); err != nil {
			return nil, err
		}
	}
	obj := s.snapshot(responseStatus(resp.FinishReason))
	for k, v := range extra {
		obj[k] = v
	}
	return json.Marshal(obj)
}

type object = map[string]any
type responseWriter struct {
	w         http.ResponseWriter
	id, model string
	created   int64
	seq       int
	asm       canon.Assembler
	items     []responseItem
}

type responseItem struct {
	id, kind  string
	toolIndex int
}

func responseStatus(reason string) string {
	if reason == canon.FinishLength || reason == canon.FinishContentFilter {
		return "incomplete"
	}
	return "completed"
}

func (it responseItem) part(r canon.Response) object {
	if it.kind == "refusal" {
		return object{"type": "refusal", "refusal": r.Refusal}
	}
	return object{"type": "output_text", "text": r.Content, "annotations": []any{}, "logprobs": []any{}}
}

func (it responseItem) render(r canon.Response, status string, initial bool) object {
	if it.kind == "function_call" {
		tc := r.ToolCalls[it.toolIndex]
		if initial {
			tc.Arguments = ""
		}
		return object{"id": it.id, "type": it.kind, "status": status, "call_id": tc.ID, "name": tc.Name, "arguments": tc.Arguments}
	}
	content := []object{}
	if !initial {
		content = append(content, it.part(r))
	}
	return object{"id": it.id, "type": "message", "role": "assistant", "status": status, "content": content}
}

func (s *responseWriter) snapshot(status string) object {
	r := s.asm.Response()
	output := make([]object, 0, len(s.items))
	for _, it := range s.items {
		output = append(output, it.render(r, status, false))
	}
	o := object{"id": "resp_" + s.id, "object": "response", "created_at": s.created, "model": s.model, "status": status, "output": output, "store": false, "usage": nil, "error": nil, "incomplete_details": nil}
	if status == "incomplete" {
		reason := "max_output_tokens"
		if r.FinishReason == canon.FinishContentFilter {
			reason = "content_filter"
		}
		o["incomplete_details"] = object{"reason": reason}
	}
	if status != "in_progress" && status != "failed" {
		u := r.Usage
		o["usage"] = object{"input_tokens": u.InputTokens, "input_tokens_details": object{"cached_tokens": u.CachedTokens}, "output_tokens": u.OutputTokens, "output_tokens_details": object{"reasoning_tokens": u.ReasoningTokens}, "total_tokens": u.InputTokens + u.OutputTokens}
	}
	return o
}

func (s *responseWriter) send(kind string, data object) error {
	if s.w == nil {
		return nil
	}
	data["type"], data["sequence_number"] = "response."+kind, s.seq
	s.seq++
	b, err := json.Marshal(data)
	if err != nil {
		return err
	}
	if _, err = fmt.Fprintf(s.w, "event: response.%s\ndata: %s\n\n", kind, b); err != nil {
		return err
	}
	return http.NewResponseController(s.w).Flush()
}

func (s *responseWriter) start() error {
	if s.seq != 0 || s.w == nil {
		return nil
	}
	for _, kind := range []string{"created", "in_progress"} {
		if err := s.send(kind, object{"response": s.snapshot("in_progress")}); err != nil {
			return err
		}
	}
	return nil
}

func (s *responseWriter) Event(ev canon.Event) error {
	if err := s.start(); err != nil {
		return err
	}
	s.asm.Add(ev)
	kind, prefix := "output_text", "msg"
	switch ev.Kind {
	case canon.EvText:
	case canon.EvRefusal:
		kind = "refusal"
	case canon.EvToolStart, canon.EvToolArgs:
		kind, prefix = "function_call", "fc"
	default:
		return nil
	}
	i := 0
	for i < len(s.items) && (s.items[i].kind != kind || s.items[i].toolIndex != ev.ToolIndex) {
		i++
	}
	if i == len(s.items) {
		it := responseItem{fmt.Sprintf("%s_%s_%d", prefix, s.id, i), kind, ev.ToolIndex}
		s.items = append(s.items, it)
		if s.w == nil {
			return nil
		}
		if err := s.send("output_item.added", object{"output_index": i, "item": it.render(s.asm.Response(), "in_progress", true)}); err != nil {
			return err
		}
		if kind != "function_call" {
			if err := s.send("content_part.added", object{"item_id": it.id, "output_index": i, "content_index": 0, "part": it.part(canon.Response{})}); err != nil {
				return err
			}
		}
	}
	if ev.Kind == canon.EvToolStart || s.w == nil {
		return nil
	}
	data := object{"item_id": s.items[i].id, "output_index": i, "delta": ev.Text}
	if kind == "function_call" {
		return s.send("function_call_arguments.delta", data)
	}
	data["content_index"] = 0
	if kind == "output_text" {
		data["logprobs"] = []any{}
	}
	return s.send(kind+".delta", data)
}

func (s *responseWriter) Close() error {
	if err := s.start(); err != nil {
		return err
	}
	r := s.asm.Response()
	status := responseStatus(r.FinishReason)
	for i, it := range s.items {
		data := object{"item_id": it.id, "output_index": i}
		if it.kind == "function_call" {
			tc := r.ToolCalls[it.toolIndex]
			data["arguments"], data["name"] = tc.Arguments, tc.Name
			if err := s.send("function_call_arguments.done", data); err != nil {
				return err
			}
		} else {
			data["content_index"] = 0
			if it.kind == "refusal" {
				data["refusal"] = r.Refusal
			} else {
				data["text"], data["logprobs"] = r.Content, []any{}
			}
			if err := s.send(it.kind+".done", data); err != nil {
				return err
			}
			if err := s.send("content_part.done", object{"item_id": it.id, "output_index": i, "content_index": 0, "part": it.part(r)}); err != nil {
				return err
			}
		}
		if err := s.send("output_item.done", object{"output_index": i, "item": it.render(r, status, false)}); err != nil {
			return err
		}
	}
	return s.send(status, object{"response": s.snapshot(status)})
}

func (s *responseWriter) Error(msg, typ string) error {
	if err := s.start(); err != nil {
		return err
	}
	o := s.snapshot("failed")
	o["error"] = object{"code": "server_error", "message": msg}
	return s.send("failed", object{"response": o})
}
