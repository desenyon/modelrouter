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

func TestInvalidPricingAndBudget(t *testing.T) {
	t.Setenv("MODELROUTER_BUDGET_USD_PER_HOUR", "2oops")
	if _, err := Load(""); err == nil {
		t.Fatal("ignored invalid budget")
	}
	t.Setenv("MODELROUTER_BUDGET_USD_PER_HOUR", "")
	for _, value := range []string{".nan", "-.inf", "-1"} {
		path := filepath.Join(t.TempDir(), "price.yaml")
		if err := os.WriteFile(path, []byte("models:\n  - id: openai/gpt-6-luna\n    price: {input: "+value+", output: 1}"), 0600); err != nil {
			t.Fatal(err)
		}
		c, err := Load(path)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := c.BuildCatalog(); err == nil {
			t.Fatalf("accepted invalid price %s", value)
		}
	}
}

func TestExpandCredentialsAsScalars(t *testing.T) {
	t.Setenv("MODELROUTER_API_KEYS", "")
	t.Setenv("MODELROUTER_API_KEY", "")
	t.Setenv("SECRET", "")
	t.Setenv("LIMIT", "7")
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("api_keys:\n - ${SECRET}\ndispatch:\n  max_in_flight: ${LIMIT}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil {
		t.Fatal("missing unquoted credential enabled open access")
	}
	const secret = "abc\n - another-key"
	t.Setenv("SECRET", secret)
	c, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(c.APIKeys) != 1 || c.APIKeys[0] != secret || c.Dispatch.MaxInFlight != 7 {
		t.Fatal("config scalar expansion altered structure")
	}
}
