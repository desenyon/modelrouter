package canon

import "testing"

func TestOutputContract(t *testing.T) {
	r := Request{ResponseFormat: &ResponseFormat{Type: FormatJSONSchema, Schema: []byte(`{"$defs":{"n":{"type":"integer","minimum":2}},"type":"object","required":["n"],"properties":{"n":{"$ref":"#/$defs/n"}},"additionalProperties":false}`)}}
	if err := r.Prepare(); err != nil {
		t.Fatal(err)
	}
	for _, v := range []string{`{}`, `{"n":1}`, `{"n":3,"extra":true}`, `{"n":"2"}`, `{"n":2}{}`} {
		if r.ValidOutput(v) {
			t.Errorf("accepted %s", v)
		}
	}
	if !r.ValidOutput(`{"n":2}`) {
		t.Error("valid response rejected")
	}
	r.ResponseFormat.Schema = []byte(`{"$ref":"file:///never"}`)
	if err := r.Prepare(); err == nil {
		t.Fatal("external schema reference accepted")
	}
}
func TestCallContract(t *testing.T) {
	r := Request{Tools: []Tool{{Name: "run", Parameters: []byte(`{"required":["x"]}`)}, {Name: "other"}}, ToolChoice: ToolChoice{Mode: ToolChoiceNamed, Name: "run"}}
	if err := r.Prepare(); err != nil {
		t.Fatal(err)
	}
	good := ToolCall{ID: "a", Name: "run", Arguments: `{"x":1}`}
	if !r.ValidCalls([]ToolCall{good}) {
		t.Fatal("valid call rejected")
	}
	for _, calls := range [][]ToolCall{nil, {good, good}, {{ID: "a", Name: "run", Arguments: "{}"}}, {{ID: "b", Name: "other", Arguments: "{}"}}} {
		if r.ValidCalls(calls) {
			t.Fatalf("accepted %v", calls)
		}
	}
}
