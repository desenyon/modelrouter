package canon

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// Compile schemas from the request alone. Never resolve filesystem or network
// resources, even if an upstream accepts external references.
type localOnly struct{}

func (localOnly) Load(string) (any, error) {
	return nil, errors.New("external schema references are disabled")
}

func compile(raw json.RawMessage) (*jsonschema.Schema, error) {
	if len(raw) > 1<<20 {
		return nil, errors.New("schema exceeds 1 MiB")
	}
	v, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	if _, ok := v.(map[string]any); !ok {
		return nil, errors.New("expected a JSON Schema object")
	}
	c := jsonschema.NewCompiler()
	c.UseLoader(localOnly{})
	const loc = "https://modelrouter.invalid/schema"
	if err := c.AddResource(loc, v); err != nil {
		return nil, err
	}
	return c.Compile(loc)
}

// Prepare validates the immutable output contract once, before dispatch.
func (r *Request) Prepare() error {
	if rf := r.ResponseFormat; rf != nil && rf.Type == FormatJSONSchema {
		schema, err := compile(rf.Schema)
		if err != nil {
			return fmt.Errorf("invalid response schema: %w", err)
		}
		r.outputSchema = schema
	}
	for i, t := range r.Tools {
		if len(t.Parameters) == 0 {
			continue
		}
		schema, err := compile(t.Parameters)
		if err != nil {
			return fmt.Errorf("invalid tool schema %q: %w", t.Name, err)
		}
		r.Tools[i].schema = schema
	}
	return nil
}

func valid(data string, schema *jsonschema.Schema, object bool) bool {
	v, err := jsonschema.UnmarshalJSON(bytes.NewBufferString(data))
	if err != nil {
		return false
	}
	if _, ok := v.(map[string]any); object && !ok {
		return false
	}
	return schema == nil || schema.Validate(v) == nil
}

func (r *Request) ValidOutput(data string) bool {
	return valid(data, r.outputSchema, r.ResponseFormat.Type == FormatJSONObject)
}

func (r *Request) ValidCalls(calls []ToolCall) bool {
	if len(calls) == 0 {
		return !r.ToolChoice.Forced()
	}
	if r.ToolChoice.Mode == ToolChoiceNone || (len(calls) > 1 && r.ParallelToolCalls != nil && !*r.ParallelToolCalls) {
		return false
	}
	seen := map[string]bool{}
	for _, call := range calls {
		if call.ID == "" || seen[call.ID] || (r.ToolChoice.Mode == ToolChoiceNamed && r.ToolChoice.Name != call.Name) {
			return false
		}
		seen[call.ID] = true
		found := false
		for _, tool := range r.Tools {
			if call.Name == tool.Name {
				found = valid(call.Arguments, tool.schema, true)
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}
