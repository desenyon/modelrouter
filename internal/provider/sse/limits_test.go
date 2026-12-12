package sse

import (
	"strings"
	"testing"
)

func TestFrameSize(t *testing.T) {
	for _, input := range []string{"data: " + strings.Repeat("a", maxEventBytes), strings.Repeat("data: "+strings.Repeat("b", 4096)+"\n", 2048)} {
		if _, err := NewReader(strings.NewReader(input)).Next(); err != ErrTooLarge {
			t.Fatal(err)
		}
	}
	text := strings.Repeat("a", 1<<17)
	e, err := NewReader(strings.NewReader("event: delta\r\ndata: " + text + "\r\ndata: end\r\n\r\n")).Next()
	if err != nil || e.Name != "delta" || string(e.Data) != text+"\nend" {
		t.Error("corrupt multiline SSE")
	}
}
