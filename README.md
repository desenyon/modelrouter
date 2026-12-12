# modelrouter

**Route Chat Completions and Responses requests across OpenAI, Anthropic, Google Gemini and compatible endpoints. Measure the trade-off between answer quality and spend before deploying.**

Send `model: "auto"`. The gateway selects a model and reasoning effort locally. You can start with the built-in predictor, then [train and replay a workload profile](docs/replay.md) from answers you have already scored. Both paths use the same constraints, spend controller, failover and streaming adapters.

```text
Chat or Responses → request features + local Model2Vec embedding
                                 │
                ┌────────────────┴─────────────────┐
                │                                  │
      Default predictor                  Optional outcome profile
      Difficulty and skill mix           Neighbors, group votes and ridge
      Catalog prices and feedback        Scores, costs and optional latency
                │                                  │
                └────────────────┬─────────────────┘
                                 ↓
              Eligible model and effort combinations
                                 ↓
           Quality, price, latency and switching trade-offs
                                 ↓
               Primary + budgeted fallbacks → stream
```

The default catalog enables 15 models and 67 model/effort combinations. The gateway filters candidates by capabilities, credentials, health and your request limits. It prefers candidates that meet the mode's quality target, then maximizes `value × quality − λ × cost − latency price × seconds − switching penalty`. If no candidate reaches the default target, the same objective ranks models within 0.02 of the best predicted score. An explicit positive `min_quality` always binds. Decisions require no remote inference once the embedder is available.

**Upgrading from v3?** Review the [migration notes](#migration) for the loopback default, model changes and stricter controls.

## Quick start

Requires **Go 1.26 or newer**, outbound HTTPS for the first embedder download, and at least one provider key for generation. No Python runtime, database, GPU, or external embedding service is required.

```sh
go install github.com/desenyon/modelrouter@latest
export OPENAI_API_KEY="your-provider-key"   # any subset of providers works
export MODELROUTER_LISTEN="127.0.0.1:8787"
modelrouter serve        # first start downloads the 30 MB embedder (sha256-pinned)
```

```sh
curl localhost:8787/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "auto",
  "messages": [{"role": "user", "content": "Write a Rust lock-free MPMC queue and explain the ABA problem"}]
}' -i
```

```
X-Modelrouter-Model: openai/gpt-6.2-sol
X-Modelrouter-Tier: sol
X-Modelrouter-Effort: medium
X-Modelrouter-Difficulty: 0.827
X-Modelrouter-P-Success: 0.812
X-Modelrouter-Est-Cost: 0.040200
X-Modelrouter-Cost: 0.038114
X-Modelrouter-Routing-Us: 74
```

Use the OpenAI SDK with `base_url` set to `http://127.0.0.1:8787/v1`. Both [Chat Completions and stateless Responses](#compatibility-and-limitations) accept the same router controls.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="local")
response = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Explain this race condition"}],
    extra_body={"router": {"mode": "quality", "max_cost_usd": 0.05}},
)
print(response.choices[0].message.content)

with client.responses.stream(
    model="auto",
    input="Explain this race condition",
    store=False,
    extra_body={"router": {"mode": "balance"}},
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

`local` is only a placeholder when gateway authentication is disabled. Set `MODELROUTER_API_KEY` (or `api_keys` in YAML) and use that key in clients when enabling authentication. **The gateway defaults to `127.0.0.1:8787` with an empty key list.** Set `MODELROUTER_LISTEN=:8787` explicitly for a container that needs to accept external traffic. Provider credentials stay on the gateway. Deployments exposed to other machines should use a TLS reverse proxy and configure client/admin authentication.

To build the checked-out source:

```sh
git clone https://github.com/desenyon/modelrouter.git
cd modelrouter
go build -o modelrouter .
./modelrouter version
./modelrouter -c config.example.yaml models
```

To provision the embedder separately (for an offline runtime):

```sh
export MODELROUTER_EMBEDDER_DIR="$PWD/.cache/embedder"
./modelrouter embedder fetch
./modelrouter embedder status
```

Set `embedder.auto_download: false` and point `embedder.dir` or `MODELROUTER_EMBEDDER_DIR` at the provisioned directory. Startup verifies the pinned files' SHA-256 digests and fails if required artifacts are missing or corrupt. A route preview needs the embedder but makes no generation call.


## Preview a real request

Pass a Chat Completions or Responses body on stdin or give `--request` a filename. Add `--configured` to limit the preview to configured providers. Otherwise it considers all catalog providers. Explicit `--model` and `--mode` flags override body values.

```sh
./modelrouter route --json --request - <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Explain binary search"}],
  "router": {"min_quality": 0.8, "max_cost_usd": 0.01, "max_total_cost_usd": 0.02}
}
JSON
```

Inspect `plan.chosen`, `plan.fallbacks`, `plan.planned_cost_usd`, `plan.candidates` and `plan.excluded`. The plan reports the selected policy and probability of that primary choice under exploration. This probability describes planning only. The actual model may differ after a failed attempt.

## Choosing models

| `model` | Meaning |
|---|---|
| `auto` | Balance mode: the cheapest model that is likely to succeed, upgraded when the gain in success justifies the extra cost |
| `auto:cost` · `auto:quality` · `auto:fast` | Other objectives (also settable via `router.mode` or the `X-Modelrouter-Mode` header) |
| `luna` · `terra` · `sol` · `astra` | Restrict to one tier; the router still picks the model and effort |
| `openai/auto` · `anthropic/auto` · `gemini/auto` | Restrict to one provider |
| `claude-sonnet-5-5`, `gpt-6.2-sol`, `gemini-3.8-flash`, … | Exactly that model (catalog id, upstream id or alias) |
| any other `gpt-*` / `claude-*` / `gemini-*` id | Passed through to that provider |

**Tiers.** The tier names follow OpenAI's own naming (gpt-6-luna < gpt-6.1-terra < gpt-6.2-sol < gpt-6.3-astra). Models from the other providers sit in the band they compete in:

| Tier | OpenAI | Anthropic | Gemini |
|---|---|---|---|
| astra | gpt-6.3-astra | claude-fable-5-2 | gemini-4-carbon |
| sol | gpt-6.2-sol | claude-opus-5-5 | gemini-4-neon, gemini-3.1-pro-preview |
| terra | gpt-6.1-terra | claude-sonnet-5-5 | gemini-4-hydrogen, gemini-3.8-flash |
| luna | gpt-6-luna | claude-haiku-5-5 | gemini-3.5-flash-lite, gemini-3.1-flash-lite |

Run `modelrouter models` for prices, limits and supported efforts. Run `modelrouter doctor` to check every catalog id against each provider's live model list (`--probe` also sends one tiny request per model).

**Per-request controls.** Set fields inside the JSON `router` object. Headers override their numeric/mode/session equivalents; allow/deny headers append to body lists.

| Body field | Header | Meaning |
|---|---|---|
| `mode` | `X-Modelrouter-Mode` | `cost`, `balance`, `quality`, `fast`; overrides the model's mode suffix |
| `max_cost_usd` | `X-Modelrouter-Max-Cost` | Hard ceiling on **estimated cost of each candidate attempt**; 0 disables it |
| `max_total_cost_usd` | `X-Modelrouter-Max-Total-Cost` | Hard ceiling on the sum of estimated costs for the primary and every planned fallback, including potential hedges |
| `max_latency_ms` | `X-Modelrouter-Max-Latency` | Soft estimated latency ceiling; may relax when no arm fits |
| `min_quality` | `X-Modelrouter-Min-Quality` | Hard predicted quality minimum for all attempts in (0,1]. Zero uses the mode target, which can relax if unattainable |
| `allow`, `deny` | `X-Modelrouter-Allow`, `X-Modelrouter-Deny` | Arrays in JSON, comma-separated values in headers; model IDs, aliases, providers, or tiers; deny wins |
| `session_id` | `X-Modelrouter-Session` | Explicit conversation affinity/cache partition |
| `explain` | `X-Modelrouter-Explain: true` | Adds `modelrouter` decision data to non-stream responses, including cache replays |
| `no_cache` | `Cache-Control: no-cache` or `no-store` | Bypass exact cache and in-flight sharing |
| `force_cache` | `X-Modelrouter-Cache: force` | Opt in despite potentially stochastic generation; `no_cache` wins |

Cost caps apply to the chosen arm **and all fallbacks**, including pinned models and relaxed plans. If none fit, chat returns 503 without calling an upstream (route preview returns 400). Uncatalogued passthrough models have unknown prices and reject a positive cost cap with 400; add a priced catalog entry first. The planner reserves the full fallback list against the total cap even if dispatch stops early. Actual invoices can differ because of token estimates, provider audio pricing, cache use and hidden reasoning. Anthropic server-side fallbacks are disabled with either cap, explicit quality minimum or allow/deny controls. `budget.usd_per_hour` is an adaptive spend target, not a hard payment limit.

Example combining a provider restriction, cap, and explanation:

```sh
curl -sS localhost:8787/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "auto", "temperature": 0,
    "messages": [{"role": "user", "content": "Summarize the following meeting notes: ..."}],
    "router": {"allow": ["openai", "gemini"], "max_cost_usd": 0.01, "explain": true}
  }'
```

`max_completion_tokens` includes reasoning tokens and takes precedence over `max_tokens`. `max_tokens` requests a visible-output limit; the dispatcher adds a bounded reasoning allowance and clamps to the model output limit. These two forms have different cache identities. Omitted/zero limits use the router default (32,768, clamped by the model).

## How it decides

**1. Features (single pass).**
- Token estimate and attachments.
- Tool count and schema size; forced `tool_choice`; whether the request is inside an agent tool loop.
- Code volume, stack traces, diffs and math density.
- Count of constraint-style lines; explicit length requests ("2000 words").
- JSON schema complexity.

**2. Embedder (required).** [Model2Vec `potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M), run in pure Go.
- WordPiece tokenizer, bit-exact with HuggingFace on the golden tests.
- Encoding is local; no service or subprocess per request.
- The last user turn dominates the embedding; the system prompt and latest tool result add context.

**3. Predictor.**
- kNN over a labeled bank of ~260 prompts. Each has a difficulty on a shared 0–1 scale, weights over eight skill axes (reasoning, coding, math, knowledge, creative, instruction, agentic, long-context) and an output length.
- Blended with a ridge-regression head. The head adds lexical rarity features: Model2Vec's Zipf weighting makes rare-token vector norms a measure of how technical the vocabulary is.
- Structural features then adjust the estimate.
- The output carries an uncertainty, which risk-averse modes add to the difficulty.

**4. Default success model.**
- An item-response-theory curve: P = σ(9·(θ − δ) + 1). θ is the model's ability dotted with the request's skill mix, plus a bonus for higher reasoning effort.
- Every reasoning-effort level is its own arm, priced with an estimate of its hidden reasoning tokens. Choosing the effort is often the biggest saving.

With `router.outcomes_path`, the router learns quality, spend and optional latency for each measured model and effort. [See how profile fitting and deployment work](docs/replay.md).

**5. Optimizer.**
- **Hard constraints:** context window, tools, vision, remote images, PDFs, audio adapter capability, JSON schema, credentials, tier/provider pins, and expected cost caps. Breakers are checked while planning and again immediately before every dispatch, including an explicit model pin.
- **Soft constraints** (relaxed only when nothing else fits): forced tool choice on models that reject it, prefill, sampling parameters.
- **Costing:** catalog prices at request time, including configured promotions and long-context surcharges. Cached input is priced as cheaper when the conversation's prefix is still warm on that model, so staying on the same model emerges from cost rather than a rule. A switching penalty and downgrade hysteresis protect coherence in agent loops.
- **Fallbacks:** prefer a different provider when a sufficiently capable eligible alternative exists; single-provider configurations and constraints can prevent that. Soft alternatives can fill a short fallback list, but cannot bypass a cost cap.

**6. Spend controller.** With `budget.usd_per_hour` set, multiplicative dual ascent adjusts λ so actual spend tracks the target.

## How it executes

- **Native adapters:**
  - OpenAI uses the Responses API, because GPT-6-class models can't call tools over Chat Completions.
  - Anthropic uses the Messages API with adaptive effort, schema sanitizing, prompt-cache markers and server-side refusal fallbacks.
  - Gemini uses `streamGenerateContent`, with thinking levels and budgets. Thought signatures are round-tripped through OpenAI-format tool-call ids.
  - Any OpenAI-compatible endpoint can be added from config.
- **Always streams upstream.** Even for non-streaming clients, every attempt is streamed, so time-to-first-token is always measured.
- **Stream peeking.** No bytes reach the client until the first visible token, so failover stays invisible until then.
- **Timeouts:**
  - First-token timeout scaled by reasoning effort.
  - Idle timeout between events. Thinking and ping events count as activity.
  - Total timeout.
- **Failover order:** a different provider first. A 429 respects `Retry-After` as a cooldown and is not counted as a health failure. A 400 skips other models on the same provider.
- **Circuit breakers:**
  - Trip on failure rate over a time window.
  - Exactly one probe in half-open, with exponential backoff after a failed probe.
  - Client disconnects and canceled hedge losers never count against a model. A canceled half-open attempt releases its probe, allowing a later request to test recovery. First-token, idle, and total-deadline expiry are timeout failures.
- **Retry budget** (token bucket) so retries can't amplify a provider outage.
- **Hedging (optional):** races a second provider when the first is slow to produce its first token. Both starts count toward `max_attempts`; a limit of one disables hedging for that request. Losing attempts are canceled and their streams/probes released. Providers may still bill work already performed by a canceled loser.
- **Output validation** checks JSON object mode, response schemas, tool choice, unique call IDs, parallel-call restrictions and each function's argument schema. Local schema references are supported. External lookups are disabled. Schemas are limited to 1 MiB each.
- **Streaming and retries** keep plain text incremental. Requests with tools or JSON output buffer the complete answer so invalid data can be retried before the first client event. Simple Markdown fences around JSON are removed. With `quality_retry` enabled, an empty or malformed answer can use another eligible arm. If attempts run out, malformed structured answers fail. The gateway returns explicit refusals directly.
- **Exact cache:** bounded in-memory LRU + TTL, eligible for temperature 0, a fixed seed, or explicit force. Canonical generation parameters, inclusive-token semantics, user/session identity, and routing constraints enter the key. Stream presentation and explanations do not. Non-streaming identical in-flight requests are deduplicated; each follower can cancel or time out independently. The leader owns the upstream context; a failed leader allows still-active followers to retry independently. Eligible successful streams populate the cache after completion. In-flight streaming requests are independent. Equivalent Chat Completions and Responses requests can reuse an entry across protocols.
- **Replay accounting:** cache hits/shared answers get fresh feedback IDs, request/latency metrics, explanations, and decision-log entries. They report zero new upstream spend and do not add upstream token/attempt metrics or refresh an upstream prompt-cache timestamp. Explicit feedback works; replays do not create implicit regeneration signals.
- **Shutdown:** the CLI drains HTTP requests for up to 30 seconds and persists learning state. Decision-log closure drains queued records, tolerates concurrent writers/repeated closure, and reports encoding/flush errors in the shutdown log.

## Learning without training data

The built-in exemplar bank is the starting point; the router then learns from use:

- **Signals:**
  - `POST /v1/feedback {"request_id": "...", "rating": "good"|"bad"}` or a `score` from 0 to 1.
  - **Regeneration:** the exact same conversation arriving again is a negative signal for the previous answer.
  - **Continuation:** the user moving on to a new turn is a weak positive.
  - Invalid JSON, refusals and empty outputs are negatives for the model that produced them.
- **What each signal updates:** the model's per-skill ability, by one gradient step of the IRT likelihood (capped at ±0.12), plus a new exemplar near this request labeled with the difficulty the outcome implies.
- **Persistence:** state is saved to `learning.state_path` and reloaded on restart.
- **Exploration (optional):** `router.explore_rate` sends a small share of traffic to the runner-up model, so the router learns about models it would otherwise never try.

## Evaluate your router

`modelrouter replay` scores the router, every fixed model, the policy using training means and the best fixed mixture at the same average spend. The [replay guide](docs/replay.md) covers confidence intervals, latency, and reproducible results. Balance mode beat the cost-matched baseline by 2.00 percentage points on the 3,729-prompt xRouteBench development split. On AutoBench, gains varied by fold. Use `--require-gain` on your own separate test set to require a positive lower bound.

```sh
modelrouter replay --train train.jsonl --test test.jsonl --mode balance
```

`modelrouter eval` checks the built-in difficulty predictor. With the pinned embedder, the 53 held-out prompts have a Spearman correlation of 0.840 and mean absolute error of 0.115. On 259 bank prompts, leaving each example out of both retrieval and regression yields 0.709 and 0.141 respectively. The routing section simulates success using hand-set model abilities. Only replay evaluates independent answer scores. Static embeddings can confuse similar topics with very different levels of difficulty.

## API

| Method | Path | |
|---|---|---|
| POST | `/v1/chat/completions` | Routed chat (streaming, tools, vision, PDFs, Gemini audio input, JSON schema); `/chat/completions` is an alias |
| POST | `/v1/responses` | Stateless text, images, inline files, function calls, structured output and SSE events. Alias `/responses` |
| POST | `/v1/route` | Decision preview without calling an upstream. Accepts either protocol or `{"prompt": "..."}` |
| POST | `/v1/feedback` | Outcome feedback for a request id |
| GET | `/v1/models` | Virtual models + catalog models with configured credentials |
| GET | `/healthz`, `/readyz` | Liveness / readiness; readiness is 503 when no configured, enabled catalog model exists |
| GET | `/metrics` | Prometheus: requests, cost, tokens, attempts, TTFT, routing latency, breakers, λ |
| GET | `/admin/state` | Breakers, budget, learned offsets, cache stats |

Requests must contain one JSON value, at most 64 MiB for chat/route. Invalid numbers, negative limits, unsupported effort/format/tool kinds, malformed audio, and forced tool choices without a matching function return 400. Chat accepts unknown top-level fields. Responses rejects unsupported top-level fields. Unsupported hosted tools are rejected instead of silently dropped.

Errors use `{"error":{"message":"...","type":"..."}}`. Authentication failures are 401; upstream rate limits are 429 (with `Retry-After` when available); upstream deadlines are 504; client cancellation uses 499; other upstream failures normally use 502. Once SSE is committed, a later error is delivered inside the stream and no replacement generation is appended.

Streaming example:

```sh
curl -N localhost:8787/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "auto", "stream": true, "stream_options": {"include_usage": true},
  "messages": [{"role": "user", "content": "Explain how a circuit breaker recovers"}]
}'
```

Feedback uses the `X-Modelrouter-Request-Id` header or the response ID (`chatcmpl-` prefix accepted):

```sh
curl localhost:8787/v1/feedback -H 'Content-Type: application/json' \
  -d '{"request_id":"REPLACE_WITH_REQUEST_ID","rating":"good"}'
```

The feedback API accepts `rating: good|bad` or `score` in [0,1]. It returns 409 when learning is disabled and 404 for unknown/expired IDs. Cached answers receive distinct feedback IDs as well. Repeating the same score is idempotent. A conflicting second explicit rating returns 409. Explicit feedback prevents later implicit labels, though it does not undo a prior implicit update. Client keys partition feedback IDs, cache entries, in-flight sharing, conversation fingerprints and affinity. Model learning, budget and provider health remain shared across the gateway.

## CLI

```sh
modelrouter serve [--mode quality]
modelrouter route "prove that every planar graph is 5-colorable"   # full decision table
modelrouter route --model terra --json "..."
modelrouter models
modelrouter doctor [--probe]
modelrouter eval
modelrouter replay --train train.jsonl --test test.jsonl
modelrouter embedder fetch|status
```

## Configuration and operation

[`config.example.yaml`](config.example.yaml) contains defaults and an extra-provider example. Load it with `modelrouter -c config.yaml serve`. YAML supports `${ENV_VAR}` expansion; dedicated environment variables override YAML. Changes take effect on restart; there is no live reload.

| Variables | Configuration |
|---|---|
| `MODELROUTER_LISTEN` | Bind address |
| `MODELROUTER_API_KEYS` (comma-separated) / `MODELROUTER_API_KEY` | Gateway client keys; plural takes precedence |
| `MODELROUTER_ADMIN_KEY` | Separate admin key |
| `MODELROUTER_MODE` | Default routing objective |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI credentials/Responses endpoint root |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` | Anthropic credentials/endpoint root |
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `GEMINI_BASE_URL` | Gemini credentials/endpoint root |
| `MODELROUTER_EMBEDDER_DIR` | Verified local model artifacts |
| `MODELROUTER_OUTCOMES_PATH` | Optional training JSONL for measured automatic routing |
| `MODELROUTER_STATE_PATH` | Learned state JSON file |
| `MODELROUTER_DECISION_LOG` | Optional append-only JSONL decision log |
| `MODELROUTER_BUDGET_USD_PER_HOUR` | Adaptive spend target |

`/v1/*` uses client keys. `/admin/state` uses the admin key when set, otherwise client authentication. `/metrics` is public by default; `telemetry.metrics_auth: true` applies admin authentication. `/healthz` and `/readyz` are public probes. Readiness counts configured, enabled catalog models; it does not make upstream calls or evaluate current breaker state. Logs and admin data can contain upstream error messages and routing metadata; control access to them.

Native providers with no key (or `disabled: true`) are excluded. Extra OpenAI-compatible providers are configured under `providers.extra`; add matching entries under `models` with ID, provider, upstream ID, tier, context, and pricing. `caps` overrides replace the complete capability set, so include all capabilities you need. Audio input currently requires native Gemini and `caps.audio: true`; setting the flag on another adapter does not add serialization support. The [catalog snapshot and sources](docs/catalog.md) cover the automatic pool as of December 12, 2026. Prices are static until updated or overridden. `doctor` checks current availability; `doctor --probe` also sends billable requests. It is not part of automated verification.

Default state lives in the OS user configuration directory under `modelrouter/learned.json`; embedder artifacts live in the OS user cache directory under `modelrouter/potion-base-8M`. Cache entries, sessions, breaker windows, retry tokens, budget history, and recent feedback IDs are process-local. Persist the learned-state file and provision artifacts for restarts; multiple gateway replicas do not share these controls. Decision logs use a bounded queue and drop records on overflow rather than block requests, so they are diagnostics rather than a billing ledger.

### Deployment controls

Set `router.catalog_only: true` to reject explicit pins to uncatalogued or disabled models. The default permits both for compatibility. Set `dispatch.max_in_flight` for process-wide concurrency, `dispatch.max_per_client` for concurrency per gateway key and `dispatch.requests_per_minute` for a per-key token bucket. The bucket starts full and refills continuously. Each zero disables that limit. Generations and previews share limits, including cache hits. Anonymous requests share one bucket. Saturated requests get 429 and `Retry-After`. Monitor `modelrouter_in_flight` and `modelrouter_rejected_total`.

The Docker image includes the checksum-verified embedder, CA certificates and a static Go binary running as UID 65532. Build with network access. Set both environment variables in the host shell before starting the server.

```sh
docker build -t modelrouter:local .
docker run --rm --network none --read-only modelrouter:local route --json hi
docker run --rm --read-only -p 127.0.0.1:8787:8787 \
  -v modelrouter-state:/state -e MODELROUTER_API_KEY -e OPENAI_API_KEY \
  modelrouter:local
```

The image binds all container interfaces. Keep the host port on loopback unless you have configured authentication and transport security. For a bind mount, ensure `/state` is writable by UID 65532.

### Package boundaries

| Package | Responsibility |
|---|---|
| `internal/api/openai`, `internal/canon` | Wire translation and common request validation |
| `internal/features`, `internal/embed`, `internal/predict` | Structural features, local Model2Vec, kNN/ridge prediction; predictor consumes a small concurrent embedder interface |
| `internal/outcome`, `internal/eval` | Workload profiles, held-out replay, baselines and predictor evaluation |
| `internal/catalog`, `internal/optimize`, `internal/router` | Immutable catalog data, constrained expected-value planning, session/learning orchestration |
| `internal/provider/*`, `internal/dispatch`, `internal/health` | Native protocols, streaming attempt lifecycle, timeout/failover/hedging and recovery |
| `internal/cache`, `internal/session`, `internal/learn`, `internal/control` | Bounded local caches/affinity, feedback updates, spend and retry control |
| `internal/gateway`, `internal/telemetry` | HTTP/auth, one finalization path for routed requests, metrics and asynchronous logs |

Provider adapters own wire formats; dispatch owns attempt lifetimes; the gateway owns request accounting. The production embedder remains required. The small embedder interface permits synthetic **test-only** vectors so HTTP/lifecycle regression tests do not depend on downloads; quality assertions continue to use the real pinned model.

## Verification and development

The repository has no separate type-checker: `go vet`, compilation, and Go tests provide static and type checks. No extra lint dependency is required.

```sh
./scripts/verify.sh
```

This checks formatting, runs `go vet`, runs the full race-enabled suite, builds the binary in a temporary directory, and smoke-tests `version`/`models`. By default it uses two workers; override `GOMAXPROCS` and `GO_TEST_PARALLEL` as needed. Local HTTP fixtures require permission to bind loopback ports. There are no live provider calls.

For full embedding, prediction-quality, learning, and legacy gateway coverage, provision artifacts and **require** them:

```sh
go run . embedder fetch
MODELROUTER_REQUIRE_EMBEDDER=1 ./scripts/verify.sh
go build -o modelrouter .
uv run scripts/sdk_smoke.py ./modelrouter  # official Python SDK and local mock upstream
```

All model-dependent test loaders honor `MODELROUTER_EMBEDDER_DIR`; without required mode they explicitly skip if artifacts are unavailable. Required mode makes missing/corrupt artifacts fail the tests and adds compiled `embedder status`/`route --json hi` smoke checks. The [CI workflow](.github/workflows/ci.yml) downloads the checksum-pinned artifacts and runs required mode on pushes and pull requests. Provider credentials are not needed. The optional hyperparameter sweep remains excluded unless `SWEEP=1`.

For fast, fully offline regressions:

```sh
go test -race ./internal/cache ./internal/api/openai ./internal/optimize ./internal/dispatch ./internal/health ./internal/telemetry
go test -race ./internal/gateway -run Offline -count=1
```

The offline gateway tests use real request decoding, prediction, optimization, cache, dispatch, metrics, feedback, and logging with synthetic vectors and a local fake provider. Adapter tests use HTTP/SSE fixtures to check native translation and stream assembly. These tests establish protocol/lifecycle behavior, not current provider availability or model quality.

```sh
go run . eval                                  # actual pinned predictor + simulated routing
go test ./internal/eval -run Sweep -v           # skips unless SWEEP=1
SWEEP=1 go test ./internal/eval -run Sweep -v    # optional expensive tuning grid
```

### Migration

**v4.1 changes**

- Both ingress protocols use the same routing policy. Tool and JSON streams wait for validation. Malformed outputs that used to pass a syntax check can now fail. Eligible streams populate the cache.
- Profiles are refit on startup. Re-run `replay` before relying on old quality or spend estimates. New limits are opt-in.
- YAML environment expansion acts on scalar values. Use a separate item per key or `MODELROUTER_API_KEYS` for a comma-separated list. Invalid learning files now block startup to protect the existing file. Restore a backup, point `MODELROUTER_STATE_PATH` at a fresh file or set `learning.disabled: true`.

**v4 changes**

- The listener defaults to loopback. Container deployments that previously relied on all interfaces should set `MODELROUTER_LISTEN` explicitly and configure authentication.
- Positive `min_quality` values reject infeasible requests. Omit the field for the previous best-effort mode behavior. Use `max_total_cost_usd` to reserve estimated cost across attempts.
- The automatic pool and the `haiku` and `fable` aliases changed. Recheck allowlists, prices and capability overrides. Explicit older model IDs remain in the catalog.
- Each client key gets separate response caching, conversation identity and feedback IDs. Identical feedback retries are idempotent. A conflicting second score returns 409.
- The prior learning file remains compatible. Loading a workload profile is optional.

From the v3 optimizer: configuration shape and virtual models are retained. Requests that relied on an over-budget fallback now fail when no arm fits; uncatalogued models with a positive cost cap require a catalog/pricing entry. Fix malformed controls instead of relying on silent coercion or dropped tools. Invalid numeric headers now return 400. Audio input is routed only to native Gemini; explicitly pinned unsupported adapters fail before generation. Cache identities now separate inclusive token limits, latency caps, sessions, and users; the cache is memory-only and starts empty on restart.

Metrics now count all successful cache/shared requests (`outcome="cache_hit"` / `"cache_shared"`) while upstream token counters count all attempts, including retries, exactly once. Update dashboards that previously assumed one upstream attempt per request. Total deadlines return 504 rather than 499. Cached feedback IDs and cached non-stream explanations are now available. Feedback state remains in the existing persisted format; no migration command is required.

From v2: v3 was a breaking architectural rewrite. Replace old tier/upstream configuration with native `providers`, `models`, and `router` objectives from the example YAML; use Go 1.26+, provision the required embedder, and update clients to `auto`, the four current tiers, or explicit provider IDs. Do not reuse v2 tuning values as v3 ability priors.

### Compatibility and limitations

- The [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) subset accepts string or message-array `input`, `instructions`, inline `input_file`, `input_image`, `function_call` and `function_call_output` history, function tools, `reasoning.effort`, `max_output_tokens`, `text.format`, sampling controls and `stream`. Send history inline. Stored responses, background processing, hosted tools and `previous_response_id` are unavailable. Pass the returned `resp_…` ID to `/v1/feedback`. Streams end with `response.completed`, `response.incomplete` or `response.failed`.
- Supports Chat Completions text, function tools/results, images, inline documents, JSON modes, and streaming. Audio input (`input_audio` with base64 `data`, `format: wav|mp3`) is currently native Gemini only. Audio-output generation, hosted tools, `file_id` references, and multiple choices (`n > 1`) are unsupported. The compatibility adapter handles text/images/tools; it does not serialize documents or audio.
- Quality, latency, input tokens, reasoning tokens, and audio costs are estimates. Only the mode default can relax when no eligible arm meets its target. Schema checks cannot establish factual correctness or authorize tool execution.
- `temperature: 0` or a seed is cache eligibility, not a cross-provider determinism guarantee. Some models/adapters omit unsupported sampling/seed controls. Force-caching is an explicit opt-in to replay a potentially stochastic result.
- First-token retries can occur before client bytes; committed streams cannot transparently switch providers. Canceled hedge losers may have incurred cost that was never reported in upstream usage. Metrics cannot reconstruct that bill.
- Cache sharing is process-local and uses the leader's lifetime. A leader cancellation can cause active followers to retry. There is no distributed singleflight, global budget, durable request queue, or shared cross-replica rate limiter.
- Static embeddings capture topic better than difficulty; hand-set ability priors and historical simulation results are not live quality guarantees. The existing catalog must be maintained as provider IDs, prices, capabilities, and availability change.
- Both cost controls apply to estimates. A provider can bill more than estimated. Use a provider-side account limit if a strict monetary boundary is required.

### Troubleshooting

| Symptom | Check |
|---|---|
| Startup says embedder missing/checksum mismatch | Run `embedder fetch`/`status` with the same directory and filesystem permissions as the server |
| `/readyz` returns 503 or routing has no eligible model | Check provider keys, disabled models, caps, allow/deny/pins, cost ceiling, and `/admin/state` cooldowns |
| 400 after upgrading | Check numeric ranges, named tool membership, supported tool/format types, and uncatalogued-model cost caps |
| Frequent 429 or 504 | Inspect attempt metrics/decision logs, upstream rate limits, reasoning effort and configured timeouts before increasing retry traffic |
| Tests appear green but report skips | Fetch the embedder and set `MODELROUTER_REQUIRE_EMBEDDER=1`; use `go test -v` to inspect individual cases |

## License

[MIT](LICENSE). The embedder (potion-base-8M) is MIT licensed by Minish Lab.
