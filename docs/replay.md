# Measure routing before deployment

Use `replay` when you have scores and bills for **every candidate on the same prompts**. It tests the same outcome estimator and optimizer used by `serve`. It makes no generation calls. The pinned local embedder must be installed or downloadable.

[LLMRouterBench](https://aclanthology.org/2026.findings-acl.1881/) found that a strong single model often matches or beats a router. [Past performance retrieval research](https://aclanthology.org/2026.eacl-srw.22/) found that simple neighbor averaging can be competitive. This implementation learns how much to rely on nearby examples and reports how much the routing decision actually buys.

## Try a local example

From a checkout, run the following commands. The tiny files have synthetic outcomes for testing plumbing only.

```sh
go build -o modelrouter .
./modelrouter embedder fetch
./modelrouter replay --mode balance \
  --train internal/eval/testdata/train.jsonl \
  --test internal/eval/testdata/test.jsonl
MODELROUTER_OUTCOMES_PATH=internal/eval/testdata/train.jsonl \
  ./modelrouter route --json "Explain merge sort"
```

## Build a workload profile

Collect representative prompts and evaluate each candidate with the same scoring rubric. For code, use a fraction of tests passed or a binary pass. For human evaluations, normalize to a consistent scale. Record actual total USD for each answer. Split prompts into train and test files before fitting. Keep related tasks and conversation variants in the same split. A feedback log for only the chosen model lacks the alternative answers needed here.

Use one JSON object per line. Each row must have the same 2–128 distinct model and effort pairs. Use enabled canonical IDs from `modelrouter models`. Include a supported effort for models that expose effort control and omit it otherwise. Scores must be in [0, 1]. A zero price is valid for a free answer. Missing prices are errors. The loader accepts up to 20,000 prompts per file and 2 MiB per line. Training needs at least two rows. Optional `latency_ms` values must be positive, at most one day and supplied for every result in both files. Use end-to-end response time. An optional top-level `group` string (up to 256 bytes) labels a workflow or prompt family. Include it on every training row or none. Inference never reads a test group. Within-file duplicates and train/test overlaps are rejected after case and whitespace normalization.

```json
{"prompt":"Compare merge sort and quicksort","results":[{"model":"openai/gpt-6-luna","effort":"low","score":0.8,"cost_usd":0.0002},{"model":"openai/gpt-6.2-sol","effort":"medium","score":1,"cost_usd":0.002}]}
```

```sh
./modelrouter -c config.yaml replay --train train.jsonl --test test.jsonl --json
```

The JSON array contains all four modes unless you specify `--mode`. Each report includes the following measures.

| Field | Interpretation |
|---|---|
| `router` | Mean held-out score, cost and optional latency of the first choice |
| `without_retrieval` | Same optimizer using per-arm training means |
| `fixed` | Every constant model and effort choice on the same test prompts |
| `matched_budget` | Highest score attainable by a prompt-independent mixture at or below the router's mean spend |
| `score_delta` | Router score minus that mixture's score. Both fields are omitted below the cheapest fixed policy |
| `paired_bootstrap` | Paired 95% percentile interval on the score delta and number of feasible resamples |
| `selected_p95_latency_ms`, `selected_latency_mae_ms` | Observed p95 and mean absolute prediction error when timings are supplied |
| `oracle` | Best score per test prompt in hindsight, breaking ties by cost, with no budget limit |
| `selections` | Counts by model and effort, including concentration on one model |
| `selected_score_rmse`, `selected_cost_mae_usd` | Prediction errors for selected answers |

The matched comparison uses **test means in hindsight**. It considers all individual arms and every pair straddling the spend cap. The weight of the expensive arm is the fraction of the gap between their mean prices that the budget can cover. This gives the best expected score under one mean-cost constraint. It is a demanding comparison, especially on small test sets.

For two or more test rows with a feasible comparison, the deterministic bootstrap draws 500 samples of whole prompts with replacement. Each draw includes the router and all alternative outcomes. It recomputes the best mixture at the resampled budget. Infeasible draws are counted separately. `--require-gain` prints the report and exits nonzero unless every selected mode has an interval entirely above zero and all draws are feasible. This test compares **score at matched spend**. It gives no credit for saving time. It conditions on a fixed training set and treats prompts as independent. Related prompts, repeated tuning and selection among modes can make it optimistic.

## How the profile works

The router embeds each training prompt once and appends ten structural features, including length, line count, answer options, punctuation and code markers. It compares the following estimators using up to 512 evenly spaced training prompts, each excluded from its own predictions.

- The global mean of each arm supplies the default estimate.
- Nearest-neighbor means use 1, 4, 16, 64 or 256 neighbors, subject to training size.
- When training groups are supplied, 1, 4, 16 or 64 neighbors vote for a group. The estimator uses all training outcomes in the winning group, excluding the held-out row. Group names are discarded.
- Multi-output ridge regression uses penalties 0.3, 3 and 30 with an unpenalized intercept. It runs for widths up to 512 when training rows cover the feature count and number at least 32. A shared Cholesky factorization and leverage correction produce leave-one-out predictions without fitting one model per excluded row.

Each target gets a separate blend of up to two predictors and the global mean. The weights are non-negative and sum to one. The score loss subtracts each prompt's mean across arms to measure relative model strengths. Cost and latency losses use the supplied units. The optimizer checks each pair's constrained least-squares solution and its boundaries. Serving uses the original score scale and clips scores to [0, 1]. Negative cost or nonpositive latency predictions revert to training means.

To deploy, set `router.outcomes_path: ./train.jsonl` or `MODELROUTER_OUTCOMES_PATH` and restart. Paths are relative to the working directory. `replay` accepts this setting in place of `--train`. The gateway loads the file once, keeps vectors and fingerprints in memory, and omits the training prompts from explanations. Protect the source file and any learned state as potentially sensitive data.

- Automatic, provider and tier routing are limited to measured arms. Exact model pins retain catalog behavior, including effort selection. Use allow/deny lists for request restrictions.
- The compatibility field `p_success` holds the expected normalized score. Only binary labels have a success-frequency interpretation. The profile replaces the hand-set ability curve for these decisions. Online ability updates do not refit the profile. Rebuild it with new scores when workloads, prices or model versions change.
- Price caps reserve the larger of the catalog estimate and predicted historical spend for each candidate. With recorded latency, historical estimates give way to live timing as usable speed observations accumulate, reaching full live weight at 20 observations. Otherwise the gateway uses predicted output size and provider speed.
- Replay assumes all measured arms are available, cold sessions and a neutral spend multiplier. It excludes cache hits, online state, exploration, retries and hedges. It fails if a test prompt cannot be served by the full pool. The format covers text prompts only. Validate agent loops, tools, attachments and live latency separately.

## AutoBench cross-validation

The optional Python 3 script uses the standard library. It downloads only the questions, score matrix and catalog from a [checksum-pinned AutoBench release](https://huggingface.co/datasets/AutoBench/router-benchmark-2026-10/tree/fd62968b8c7ef21206098c19ac4f8d3db867c044) into the ignored `.cache/autobench` directory.

```sh
go build -o modelrouter .
python3 scripts/autobench.py --cross-validate ./modelrouter
./modelrouter -c .cache/autobench/catalog.yaml replay \
  --train .cache/autobench/train.jsonl --test .cache/autobench/test.jsonl
```

Autobench, [*Do LLM Routers Pay for Themselves?*](https://autobench.org/reports/router-benchmark-2026.pdf), 2026. Questions, scores and costs are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is a separate local evaluation. It uses only original cells, rescales scores as `(score − 1) / 4` with an upper bound of 1 for floating-point noise, and drops 49 of 252 questions with missing outcomes. The remaining 203 prompts cover all 20 models. Those historical IDs live in an offline catalog with uniform tier and speed assumptions. They are separate from the gateway's current provider lineup.

Prompts are sorted by SHA-256 of the source ID. The single split trains on 162 and tests on 41. Five-fold evaluation reserves each contiguous fifth in turn and refits on the rest. The table reports prompt-weighted mean differences against each fold's matched-cost baseline, in normalized score units.

| Mode | Mean score delta | Folds above baseline |
|---|---:|---:|
| Cost | −0.00057 | 2/5 |
| Balance | −0.00186 | 2/5 |
| Quality | +0.00055 | 3/5 |
| Fast | −0.00021 | 1/5 |

These are development results. The initial split informed the choice to fit relative advantages. Effects were small and varied by fold. The benchmark has no measured latency, and excluding missing cells can bias the sample. Use a fresh evaluation set for deployment decisions.

## xRouteBench with measured response times

The optional importer uses [Feng et al., LLMRouter](https://arxiv.org/abs/2608.06867) and the [pinned xRouteBench generic split](https://huggingface.co/datasets/ulab-ai/xRouteBench/tree/ea4b6e1b29d9a734f55f0a637baf326bad6aa681). It verifies three Parquet checksums and writes an offline catalog and JSONL under `.cache/xroute`. Use `uv` to run the pinned DuckDB dependency.

```sh
go build -o modelrouter .
uv run scripts/xroute.py
./modelrouter replay -c .cache/xroute/catalog.yaml \
  --train .cache/xroute/train.jsonl --test .cache/xroute/test.jsonl --json
```

The source contains 18 historical models and 13 task types. Normalized duplicates are removed in source embedding-ID order, reserving test prompts first. That leaves 4,487 training prompts after two exclusions and 3,729 test prompts. Training groups come from `task_name`. Test inputs contain only the query and the outcomes used for scoring. The importer uses `performance` directly, estimates USD from recorded input and output tokens at the dataset's listed per-million prices, and interprets `response_time` as seconds. These are historical timings and reconstructed costs. No requests went to these models.

| Mode | Mean score | USD per 1,000 | Mean time | p95 time | Score delta vs matched spend | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Cost | 0.7695 | 0.1647 | 3.033 s | 7.705 s | +0.0082 | [−0.0028, +0.0180] |
| Balance | 0.7845 | 0.2481 | 3.243 s | 7.705 s | +0.0107 | [+0.0013, +0.0202] |
| Quality | 0.7853 | 0.2495 | 3.445 s | 8.049 s | +0.0113 | [+0.0019, +0.0211] |
| Fast | 0.7360 | 0.1884 | 2.017 s | 6.231 s | −0.0289 | [−0.0415, −0.0163] |

All 500 draws were feasible in every mode. Fast mode reduced average time from the matched mixture's 3.478 s to 2.017 s at a 2.89 percentage point score loss. For comparison, the v4.0 estimator without group or timing data scored 0.7806 in balance mode at $0.2849 per thousand on the same prompts. The v4.1 balance result reduces that estimated spend by 12.9%.

These are development measurements. Although fitting uses training rows only, we examined the test results while iterating on the estimator. The intervals omit that model-selection uncertainty. They do not establish a general advantage on unseen workloads or the current provider catalog.
