package lru

import "testing"

func TestOversize(t *testing.T) {
	c := New[string, int](2, 5, 0)
	c.Put("a", 1, 2)
	c.Put("b", 2, 6)
	if c.Len() != 1 || c.Cost() != 2 {
		t.Fatal("oversized entry displaced good data")
	}
	c.Put("a", 3, 6)
	if c.Len() != 0 {
		t.Fatal("stale value")
	}
}
