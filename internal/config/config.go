// Package config loads gateway settings from YAML plus environment variables.
package config

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/desenyon/modelrouter/internal/catalog"
	"github.com/desenyon/modelrouter/internal/optimize"
)

// Config is the full gateway configuration.
type Config struct {
	Listen    string          `yaml:"listen"`
	APIKeys   []string        `yaml:"api_keys"`  // gateway client keys; empty = open
	AdminKey  string          `yaml:"admin_key"` // protects /admin/* (and /metrics if metrics_auth)
	Providers ProvidersConfig `yaml:"providers"`
	Models    []ModelOverride `yaml:"models"`
	Router    RouterConfig    `yaml:"router"`
	Budget    BudgetConfig    `yaml:"budget"`
	Dispatch  DispatchConfig  `yaml:"dispatch"`
	Cache     CacheConfig     `yaml:"cache"`
	Embedder  EmbedderConfig  `yaml:"embedder"`
	Learning  LearningConfig  `yaml:"learning"`
	Telemetry TelemetryConfig `yaml:"telemetry"`
}

// ProviderConfig configures one native provider.
type ProviderConfig struct {
	APIKey          string `yaml:"api_key"`
	BaseURL         string `yaml:"base_url"`
	Organization    string `yaml:"organization"`     // OpenAI only
	ServerFallbacks *bool  `yaml:"server_fallbacks"` // Anthropic only (default true)
	Disabled        bool   `yaml:"disabled"`
}

// ExtraProvider is an OpenAI Chat Completions–compatible endpoint.
type ExtraProvider struct {
	Name      string            `yaml:"name"`
	BaseURL   string            `yaml:"base_url"`
	APIKey    string            `yaml:"api_key"`
	APIKeyEnv string            `yaml:"api_key_env"`
	Headers   map[string]string `yaml:"headers"`
}

// ProvidersConfig holds provider credentials and endpoints.
type ProvidersConfig struct {
	OpenAI    ProviderConfig  `yaml:"openai"`
	Anthropic ProviderConfig  `yaml:"anthropic"`
	Gemini    ProviderConfig  `yaml:"gemini"`
	Extra     []ExtraProvider `yaml:"extra"`
}

// ModelOverride patches a built-in model or defines a new one.
type ModelOverride struct {
	ID            string             `yaml:"id"`
	Provider      string             `yaml:"provider"`
	UpstreamID    string             `yaml:"upstream_id"`
	Aliases       []string           `yaml:"aliases"`
	Tier          string             `yaml:"tier"`
	Enabled       *bool              `yaml:"enabled"`
	Context       int                `yaml:"context"`
	MaxOutput     int                `yaml:"max_output"`
	Price         *catalog.Pricing   `yaml:"price"`
	Caps          *catalog.Caps      `yaml:"caps"`
	Thinking      string             `yaml:"thinking"`
	Efforts       []string           `yaml:"efforts"`
	DefaultEffort string             `yaml:"default_effort"`
	Ability       map[string]float64 `yaml:"ability"`
	TTFTms        float64            `yaml:"ttft_ms"`
	TPS           float64            `yaml:"tps"`
}

// RouterConfig controls routing objectives.
type RouterConfig struct {
	CatalogOnly   bool                          `yaml:"catalog_only"`
	OutcomesPath  string                        `yaml:"outcomes_path"`
	DefaultMode   string                        `yaml:"default_mode"`
	Objectives    map[string]optimize.Objective `yaml:"objectives"`
	ExploreRate   float64                       `yaml:"explore_rate"`
	SwitchPenalty float64                       `yaml:"switch_penalty_usd"`
	ShowHeaders   *bool                         `yaml:"show_headers"`
}

// BudgetConfig sets the spend target.
type BudgetConfig struct {
	USDPerHour float64 `yaml:"usd_per_hour"`
}

// DispatchConfig controls retries, hedging and timeouts.
type DispatchConfig struct {
	MaxInFlight       int           `yaml:"max_in_flight"`
	MaxPerClient      int           `yaml:"max_per_client"`
	RequestsPerMinute int           `yaml:"requests_per_minute"`
	MaxAttempts       int           `yaml:"max_attempts"`
	RetryRatio        float64       `yaml:"retry_ratio"`
	ConnectTimeout    time.Duration `yaml:"connect_timeout"`
	FirstTokenTimeout time.Duration `yaml:"first_token_timeout"` // base; scaled by reasoning effort
	IdleTimeout       time.Duration `yaml:"idle_timeout"`
	TotalTimeout      time.Duration `yaml:"total_timeout"`
	Hedge             bool          `yaml:"hedge"`
	HedgeMinDelay     time.Duration `yaml:"hedge_min_delay"`
	QualityRetry      *bool         `yaml:"quality_retry"`
}

// CacheConfig controls the exact-match response cache.
type CacheConfig struct {
	Enabled  *bool         `yaml:"enabled"`
	MaxBytes int64         `yaml:"max_bytes"`
	TTL      time.Duration `yaml:"ttl"`
}

// EmbedderConfig locates the (required) embedding model.
type EmbedderConfig struct {
	Dir          string `yaml:"dir"`
	AutoDownload *bool  `yaml:"auto_download"`
}

// LearningConfig controls online learning.
type LearningConfig struct {
	Disabled      bool          `yaml:"disabled"`
	StatePath     string        `yaml:"state_path"`
	LearningRate  float64       `yaml:"learning_rate"`
	FlushInterval time.Duration `yaml:"flush_interval"`
}

// TelemetryConfig controls logs and metrics.
type TelemetryConfig struct {
	DecisionLog string  `yaml:"decision_log"`
	Sample      float64 `yaml:"sample"`
	MetricsAuth bool    `yaml:"metrics_auth"`
}

// Default returns the default configuration.
func Default() Config {
	return Config{
		Listen: "127.0.0.1:8787",
		Router: RouterConfig{DefaultMode: "balance", SwitchPenalty: 0.0005, ShowHeaders: new(true)},
		Dispatch: DispatchConfig{
			MaxAttempts: 3, RetryRatio: 0.2, ConnectTimeout: 10 * time.Second,
			FirstTokenTimeout: 30 * time.Second, IdleTimeout: 120 * time.Second, TotalTimeout: 20 * time.Minute,
			HedgeMinDelay: 2 * time.Second, QualityRetry: new(true),
		},
		Cache:     CacheConfig{Enabled: new(true), MaxBytes: 64 << 20, TTL: 10 * time.Minute},
		Embedder:  EmbedderConfig{AutoDownload: new(true)},
		Learning:  LearningConfig{LearningRate: 0.004, FlushInterval: 30 * time.Second},
		Telemetry: TelemetryConfig{Sample: 1},
	}
}

// Load reads YAML (optional) and overlays environment variables.
func Load(path string) (Config, error) {
	cfg := Default()
	if path != "" {
		b, err := os.ReadFile(path)
		if err != nil {
			return Config{}, fmt.Errorf("read config: %w", err)
		}
		if err := decodeConfig(b, &cfg); err != nil {
			return Config{}, fmt.Errorf("parse config: %w", err)
		}
	}
	if err := applyEnv(&cfg); err != nil {
		return Config{}, err
	}
	if cfg.Learning.StatePath == "" {
		if dir, err := os.UserConfigDir(); err == nil {
			cfg.Learning.StatePath = filepath.Join(dir, "modelrouter", "learned.json")
		}
	}
	return cfg, cfg.Validate()
}

// Expand scalar values after parsing so an unset client key cannot silently
// collapse the key list and a secret cannot change the YAML structure.
func decodeConfig(data []byte, c *Config) error {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	var root yaml.Node
	if err := dec.Decode(&root); err != nil {
		if err == io.EOF {
			return nil
		}
		return err
	}
	if dec.Decode(new(yaml.Node)) != io.EOF {
		return fmt.Errorf("expected one YAML document")
	}
	var expand func(*yaml.Node)
	expand = func(n *yaml.Node) {
		if n.Kind == yaml.ScalarNode && n.Tag == "!!str" && strings.Contains(n.Value, "$") {
			n.Value = os.ExpandEnv(n.Value)
			if n.Style == 0 && n.Value != "" {
				// Preserve unquoted numeric and boolean settings.
				n.Tag = ""
				n.Tag = n.ShortTag()
				if n.Tag == "!!null" {
					n.Tag = "!!str"
				}
			}
		}
		for _, child := range n.Content {
			expand(child)
		}
	}
	expand(&root)
	return root.Decode(c)
}

func applyEnv(c *Config) error {
	set := func(dst *string, keys ...string) {
		for _, k := range keys {
			if v := os.Getenv(k); v != "" {
				*dst = v
				return
			}
		}
	}
	set(&c.Listen, "MODELROUTER_LISTEN")
	if v := os.Getenv("MODELROUTER_API_KEYS"); v != "" {
		c.APIKeys = strings.Split(v, ",")
		for i := range c.APIKeys {
			c.APIKeys[i] = strings.TrimSpace(c.APIKeys[i])
		}
	} else if v := os.Getenv("MODELROUTER_API_KEY"); v != "" {
		c.APIKeys = []string{v}
	}
	set(&c.AdminKey, "MODELROUTER_ADMIN_KEY")
	set(&c.Router.OutcomesPath, "MODELROUTER_OUTCOMES_PATH")
	set(&c.Router.DefaultMode, "MODELROUTER_MODE")
	set(&c.Providers.OpenAI.APIKey, "OPENAI_API_KEY")
	set(&c.Providers.OpenAI.BaseURL, "OPENAI_BASE_URL")
	set(&c.Providers.Anthropic.APIKey, "ANTHROPIC_API_KEY")
	set(&c.Providers.Anthropic.BaseURL, "ANTHROPIC_BASE_URL")
	set(&c.Providers.Gemini.APIKey, "GEMINI_API_KEY", "GOOGLE_API_KEY")
	set(&c.Providers.Gemini.BaseURL, "GEMINI_BASE_URL")
	set(&c.Embedder.Dir, "MODELROUTER_EMBEDDER_DIR")
	set(&c.Learning.StatePath, "MODELROUTER_STATE_PATH")
	set(&c.Telemetry.DecisionLog, "MODELROUTER_DECISION_LOG")
	if v := os.Getenv("MODELROUTER_BUDGET_USD_PER_HOUR"); v != "" {
		target, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return fmt.Errorf("MODELROUTER_BUDGET_USD_PER_HOUR must be numeric")
		}
		c.Budget.USDPerHour = target
	}
	for i := range c.Providers.Extra {
		e := &c.Providers.Extra[i]
		if e.APIKey == "" && e.APIKeyEnv != "" {
			e.APIKey = os.Getenv(e.APIKeyEnv)
		}
	}
	return nil
}

func nonnegative(xs ...float64) bool {
	for _, x := range xs {
		if math.IsInf(x, 0) || math.IsNaN(x) || x < 0 {
			return false
		}
	}
	return true
}

// Validate checks settings.
func (c Config) Validate() error {
	if c.Dispatch.MaxInFlight < 0 || c.Dispatch.MaxPerClient < 0 || c.Dispatch.RequestsPerMinute < 0 {
		return fmt.Errorf("dispatch concurrency and request limits must be non-negative")
	}
	seenKeys := map[string]bool{}
	for _, k := range c.APIKeys {
		if seenKeys[k] {
			return fmt.Errorf("api_keys: duplicate client key")
		}
		seenKeys[k] = true
		if strings.TrimSpace(k) == "" {
			return fmt.Errorf("api_keys: blank key (check environment variables)")
		}
	}
	if c.Listen == "" {
		return fmt.Errorf("listen address is required")
	}
	if _, ok := optimize.ParseMode(c.Router.DefaultMode); !ok {
		return fmt.Errorf("unknown router.default_mode %q (cost|balance|quality|fast)", c.Router.DefaultMode)
	}
	if !nonnegative(c.Budget.USDPerHour, c.Router.SwitchPenalty, c.Router.ExploreRate, c.Learning.LearningRate, c.Dispatch.RetryRatio) {
		return fmt.Errorf("budget, penalties, and rates must be finite and non-negative")
	}
	seenModes := map[optimize.Mode]bool{}
	for k, obj := range c.Router.Objectives {
		if !nonnegative(obj.Floor, obj.LatencyUSD, obj.ValueUSD, obj.Risk) || obj.Floor > 1 {
			return fmt.Errorf("router.objectives: invalid parameters for %q", k)
		}
		mode, ok := optimize.ParseMode(k)
		if !ok {
			return fmt.Errorf("router.objectives: unknown mode %q", k)
		}
		if seenModes[mode] {
			return fmt.Errorf("router.objectives: duplicate mode %q", mode)
		}
		seenModes[mode] = true
	}
	if c.Router.ExploreRate < 0 || c.Router.ExploreRate > 0.2 {
		return fmt.Errorf("router.explore_rate must be in [0, 0.2]")
	}
	seenProviders := map[string]bool{}
	for _, e := range c.Providers.Extra {
		if seenProviders[e.Name] {
			return fmt.Errorf("providers.extra: duplicate provider %q", e.Name)
		}
		seenProviders[e.Name] = true
		if e.Name == "" || e.BaseURL == "" {
			return fmt.Errorf("providers.extra entries need name and base_url")
		}
		switch e.Name {
		case "openai", "anthropic", "gemini":
			return fmt.Errorf("providers.extra name %q collides with a native provider", e.Name)
		}
	}
	return nil
}

// Objectives merges configured objectives over defaults.
func (c Config) Objectives() map[optimize.Mode]optimize.Objective {
	out := optimize.DefaultObjectives()
	for k, v := range c.Router.Objectives {
		m, _ := optimize.ParseMode(k)
		base := out[m]
		if v.ValueUSD > 0 {
			base.ValueUSD = v.ValueUSD
		}
		if v.Floor > 0 {
			base.Floor = v.Floor
		}
		if v.LatencyUSD > 0 {
			base.LatencyUSD = v.LatencyUSD
		}
		if v.Risk > 0 {
			base.Risk = v.Risk
		}
		out[m] = base
	}
	return out
}

// BuildCatalog merges model overrides into the built-in catalog.
func (c Config) BuildCatalog() (*catalog.Catalog, error) {
	models := catalog.Builtin()
	byID := map[string]*catalog.Model{}
	for _, m := range models {
		byID[m.ID] = m
	}
	for _, o := range c.Models {
		if price := o.Price; price != nil && (price.LongThreshold < 0 || !nonnegative(price.Input, price.Output, price.CachedIn, price.CacheWrite, price.LongInMult, price.LongOutMult)) {
			return nil, fmt.Errorf("models: %s: prices and multipliers must be finite and non-negative", o.ID)
		}
		if !nonnegative(o.TTFTms, o.TPS) || o.MaxOutput < 0 || o.Context < 0 {
			return nil, fmt.Errorf("models: %s: invalid speed or token limit", o.ID)
		}
		m, exists := byID[o.ID]
		if !exists {
			if o.Provider == "" || o.UpstreamID == "" || o.Tier == "" || o.Context == 0 || o.Price == nil {
				return nil, fmt.Errorf("models: new model %q needs provider, upstream_id, tier, context, price", o.ID)
			}
			m = &catalog.Model{ID: o.ID, Provider: o.Provider, UpstreamID: o.UpstreamID, Enabled: true, Display: o.ID,
				Caps: catalog.Caps{Tools: true, JSONSchema: true, Sampling: true, Prefill: true}}
			models = append(models, m)
			byID[o.ID] = m
		}
		if o.Provider != "" {
			m.Provider = o.Provider
		}
		if o.UpstreamID != "" {
			m.UpstreamID = o.UpstreamID
		}
		if len(o.Aliases) > 0 {
			m.Aliases = o.Aliases
		}
		if o.Tier != "" {
			t, ok := catalog.ParseTier(o.Tier)
			if !ok {
				return nil, fmt.Errorf("models: %s: unknown tier %q", o.ID, o.Tier)
			}
			m.Tier = t
		}
		if o.Enabled != nil {
			m.Enabled = *o.Enabled
		}
		if o.Context > 0 {
			m.Context = o.Context
		}
		if o.MaxOutput > 0 {
			m.MaxOutput = o.MaxOutput
		}
		if o.Price != nil {
			m.Price = *o.Price
			m.PromoPrice = nil
		}
		if o.Caps != nil {
			m.Caps = *o.Caps
		}
		if o.Thinking != "" {
			m.ThinkingStyle = o.Thinking
		}
		if len(o.Efforts) > 0 {
			m.Efforts = o.Efforts
		}
		if o.DefaultEffort != "" {
			m.DefaultEffort = o.DefaultEffort
		}
		for k, v := range o.Ability {
			a, ok := catalog.ParseAxis(k)
			if !ok {
				return nil, fmt.Errorf("models: %s: unknown ability axis %q", o.ID, k)
			}
			if !nonnegative(v) || v > 1 {
				return nil, fmt.Errorf("models: %s: invalid ability for %s", o.ID, k)
			}
			m.Ability[a] = v
		}
		if !exists {
			// Unknown model without abilities: seed from its tier's typical level.
			lvl := []float64{0.62, 0.8, 0.88, 0.94}[m.Tier.Rank()]
			for a := range m.Ability {
				if _, set := o.Ability[catalog.AxisNames[a]]; !set {
					m.Ability[a] = lvl
				}
			}
		}
		if o.TTFTms > 0 {
			m.TTFTms = o.TTFTms
		}
		if o.TPS > 0 {
			m.TPS = o.TPS
		}
		if m.MaxOutput == 0 {
			m.MaxOutput = 8192
		}
	}
	return catalog.New(models)
}

// CacheEnabled reports whether the response cache is on.
func (c Config) CacheEnabled() bool { return c.Cache.Enabled == nil || *c.Cache.Enabled }

// ShowHeaders reports whether X-Modelrouter-* headers are emitted.
func (c Config) ShowHeaders() bool { return c.Router.ShowHeaders == nil || *c.Router.ShowHeaders }

// AutoDownload reports whether the embedder may be fetched automatically.
func (c Config) AutoDownload() bool {
	return c.Embedder.AutoDownload == nil || *c.Embedder.AutoDownload
}

// QualityRetry reports whether bad non-stream outputs are retried.
func (c Config) QualityRetry() bool {
	return c.Dispatch.QualityRetry == nil || *c.Dispatch.QualityRetry
}

// AnthropicServerFallbacks reports whether server-side refusal fallbacks are enabled.
func (c Config) AnthropicServerFallbacks() bool {
	return c.Providers.Anthropic.ServerFallbacks == nil || *c.Providers.Anthropic.ServerFallbacks
}
