package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"

	"github.com/desenyon/modelrouter/internal/canon"
)

// The gateway is stateless. Require the caller to supply the full input
// history so failover never depends on a particular provider's stored IDs.
type responseRequest struct {
	Model           string          `json:"model"`
	Instructions    string          `json:"instructions"`
	Input           json.RawMessage `json:"input"`
	MaxOutputTokens int             `json:"max_output_tokens"`
	Temperature     *float64        `json:"temperature"`
	TopP            *float64        `json:"top_p"`
	Stream          bool            `json:"stream"`
	Store           bool            `json:"store"`
	Background      bool            `json:"background"`
	Previous        string          `json:"previous_response_id"`
	Tools           []struct {
		Type string `json:"type"`
		chatFunction
	} `json:"tools"`
	ToolChoice json.RawMessage `json:"tool_choice"`
	Parallel   *bool           `json:"parallel_tool_calls"`
	Reasoning  struct {
		Effort string `json:"effort"`
	} `json:"reasoning"`
	Text struct {
		Format *struct {
			Type string `json:"type"`
			formatSchema
			Description string `json:"description"`
		} `json:"format"`
	} `json:"text"`
	User   string               `json:"user"`
	Router *canon.RouterOptions `json:"router"`
}

func DecodeResponses(r io.Reader) (*canon.Request, error) {
	var v responseRequest
	if err := decodeBody(r, &v, true); err != nil {
		return nil, err
	}
	if v.Store || v.Background || v.Previous != "" {
		return nil, fmt.Errorf("stateless gateway requires inline history, store=false and background=false")
	}
	cr := chatRequest{Model: v.Model, MaxCompletionTokens: v.MaxOutputTokens, Temperature: v.Temperature, TopP: v.TopP, Stream: v.Stream, User: v.User, Router: v.Router, ReasoningEffort: v.Reasoning.Effort, ParallelToolCalls: v.Parallel, ToolChoice: v.ToolChoice}
	if v.Instructions != "" {
		raw, _ := json.Marshal(v.Instructions)
		cr.Messages = append(cr.Messages, chatMessage{Role: canon.RoleDeveloper, Content: raw})
	}
	if f := v.Text.Format; f != nil {
		cr.ResponseFormat = &responseFormat{Type: f.Type, JSONSchema: &f.formatSchema}
	}
	for _, t := range v.Tools {
		if t.Type != "function" {
			return nil, fmt.Errorf("unsupported tool type %q", t.Type)
		}
		cr.Tools = append(cr.Tools, chatTool{Type: t.Type, Function: t.chatFunction})
	}
	if len(v.Input) > 0 && v.Input[0] == '"' {
		cr.Messages = append(cr.Messages, chatMessage{Role: canon.RoleUser, Content: v.Input})
	} else {
		var items []struct {
			Type      string          `json:"type"`
			Role      string          `json:"role"`
			Content   json.RawMessage `json:"content"`
			CallID    string          `json:"call_id"`
			Name      string          `json:"name"`
			Arguments string          `json:"arguments"`
			Output    json.RawMessage `json:"output"`
		}
		if err := json.Unmarshal(v.Input, &items); err != nil || len(items) == 0 {
			return nil, fmt.Errorf("input must be a string or non-empty item array")
		}
		for i, item := range items {
			m := chatMessage{Role: item.Role, Content: item.Content}
			switch item.Type {
			case "", "message":
				if m.Role == canon.RoleTool || m.Role == "function" {
					return nil, fmt.Errorf("use function_call_output for tool results")
				}
			case "function_call":
				if item.CallID == "" || item.Name == "" || !json.Valid([]byte(item.Arguments)) {
					return nil, fmt.Errorf("invalid function_call at input[%d]", i)
				}
				tc := chatToolCall{Type: "function", ID: item.CallID}
				tc.Function.Name, tc.Function.Arguments = item.Name, item.Arguments
				if n := len(cr.Messages); n > 0 && cr.Messages[n-1].Role == canon.RoleAssistant {
					cr.Messages[n-1].ToolCalls = append(cr.Messages[n-1].ToolCalls, tc)
					continue
				}
				cr.Messages = append(cr.Messages, chatMessage{Role: canon.RoleAssistant, ToolCalls: []chatToolCall{tc}})
				continue
			case "function_call_output":
				if item.CallID == "" {
					return nil, fmt.Errorf("missing call_id at input[%d]", i)
				}
				m = chatMessage{Role: canon.RoleTool, ToolCallID: item.CallID, Content: item.Output}
			default:
				return nil, fmt.Errorf("unsupported input item %q", item.Type)
			}
			content, err := responseContent(m.Content)
			if err != nil {
				return nil, fmt.Errorf("input[%d]: %w", i, err)
			}
			m.Content = content
			cr.Messages = append(cr.Messages, m)
		}
	}
	req, err := cr.canonical()
	if err == nil {
		req.Responses = true
	}
	return req, err
}

func responseContent(raw json.RawMessage) (json.RawMessage, error) {
	if len(raw) > 0 && raw[0] == '"' {
		return raw, nil
	}
	var parts []struct {
		Type    string `json:"type"`
		Text    string `json:"text"`
		Refusal string `json:"refusal"`
		Image   string `json:"image_url"`
		Detail  string `json:"detail"`
		Data    string `json:"file_data"`
		Name    string `json:"filename"`
		FileID  string `json:"file_id"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil || len(parts) == 0 {
		return nil, fmt.Errorf("expected text or content parts")
	}
	var out []map[string]any
	for _, p := range parts {
		if p.FileID != "" {
			return nil, fmt.Errorf("file IDs are provider-specific, send inline data")
		}
		switch p.Type {
		case "input_text", "output_text", "refusal":
			if p.Type == "refusal" {
				p.Text = p.Refusal
			}
			out = append(out, map[string]any{"type": "text", "text": p.Text})
		case "input_image":
			if p.Image == "" {
				return nil, fmt.Errorf("image_url required")
			}
			out = append(out, map[string]any{"type": "image_url", "image_url": map[string]string{"url": p.Image, "detail": p.Detail}})
		case "input_file":
			if p.Data == "" {
				return nil, fmt.Errorf("file_data required")
			}
			out = append(out, map[string]any{"type": "file", "file": map[string]string{"file_data": p.Data, "filename": p.Name}})
		default:
			return nil, fmt.Errorf("unsupported content type %q", p.Type)
		}
	}
	return json.Marshal(out)
}

// DecodePreview accepts either client protocol without dispatching a request.
func DecodePreview(r io.Reader) (*canon.Request, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxBodyBytes+1))
	if err != nil {
		return nil, err
	}
	if len(b) > MaxBodyBytes {
		return nil, fmt.Errorf("body exceeds %d bytes", MaxBodyBytes)
	}
	var fields struct {
		Input json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(b, &fields); err != nil {
		return nil, err
	}
	if fields.Input != nil {
		return DecodeResponses(bytes.NewReader(b))
	}
	return Decode(bytes.NewReader(b))
}
