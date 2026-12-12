package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestIndependentDefaultFlags(t *testing.T) {
	c := Default()
	*c.Embedder.AutoDownload = false
	if !c.CacheEnabled() || !c.ShowHeaders() || !c.QualityRetry() {
		t.Fatal("unrelated defaults changed")
	}
	if c.Listen != "127.0.0.1:8787" {
		t.Fatalf("unsafe default listen address %q", c.Listen)
	}
}

func TestMissingKeyVariableFailsClosed(t *testing.T) {
	t.Setenv("MODELROUTER_API_KEYS", "")
	t.Setenv("MODELROUTER_API_KEY", "")
	t.Setenv("CLIENT_SECRET", "")
	path := filepath.Join(t.TempDir(), "test.yaml")
	if err := os.WriteFile(path, []byte("api_keys: ['${CLIENT_SECRET}']"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("accepted a blank client key")
	}
}
