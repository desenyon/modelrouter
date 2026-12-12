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

Use one JSON object per line. Each row must have the same 2–128 distinct model and effort pairs. Use enabled canonical IDs from `modelrouter models`. Include a supported effort for models that expose effort control and omit it otherwise. Scores must be in [0, 1]. A zero price is valid for a free answer. Missing prices are errors. The loader accepts up to 20,000 prompts per file and 2 MiB per line. Training needs at least two rows. Within-file duplicates and train/test overlaps are rejected after case and whitespace normalization.

```json
{"prompt":"Compare merge sort and quicksort","results":[{"model":"openai/gpt-6-luna","effort":"low","score":0.8,"cost_usd":0.0002},{"model":"openai/gpt-6.2-sol","effort":"medium","score":1,"cost_usd":0.002}]}
```

```sh
./modelrouter -c config.yaml replay --train train.jsonl --test test.jsonl --json
```

The JSON array contains all four modes unless you specify `--mode`. Each report includes the following measures.

| Field | Interpretation |
|---|---|
| `router` | Mean held-out score and billed cost of the first choice |
| `without_retrieval` | Same optimizer using per-arm training means, with latency still estimated |
| `fixed` | Every constant model and effort choice on the same test prompts |
| `matched_budget` | Highest score attainable by a prompt-independent mixture at or below the router's mean spend |
| `score_delta` | Router score minus that mixture's score. Both fields are omitted below the cheapest fixed policy |
| `oracle` | Best score per test prompt in hindsight, breaking ties by cost, with no budget limit |
| `selections` | Counts by model and effort, including concentration on one model |
| `selected_score_rmse`, `selected_cost_mae_usd` | Prediction errors for selected answers |

The matched comparison uses **test means in hindsight**. It considers all individual arms and every pair straddling the spend cap. The weight of the expensive arm is the fraction of the gap between their mean prices that the budget can cover. This gives the best expected score under one mean-cost constraint. It is a demanding comparison, especially on small test sets.

## How the profile works

For each training prompt, the router embeds the text once and stores a vector and aligned outcomes. It estimates one retrieval weight for quality and another for cost. During fitting each validation prompt is excluded from both its neighbors and the global means. Up to 256 evenly spaced training rows are used for validation. Candidate neighbor counts are 1, 4, 16 and 64 when available.

For quality, fitting subtracts each prompt's average across models to isolate **relative advantage**. For cost it uses USD directly. A least-squares fit constrained to [0, 1] chooses how much to move from each arm's global mean toward its nearest-neighbor mean. Zero weight keeps the global estimate. The winning neighborhood and weight minimize training validation error. Serving blends the original scores so the quality floor stays on the user's scale.

To deploy, set `router.outcomes_path: ./train.jsonl` or `MODELROUTER_OUTCOMES_PATH` and restart. Paths are relative to the working directory. `replay` accepts this setting in place of `--train`. The gateway loads the file once, keeps vectors and fingerprints in memory, and omits the training prompts from explanations. Protect the source file and any learned state as potentially sensitive data.

- Automatic, provider and tier routing are limited to measured arms. Exact model pins retain catalog behavior, including effort selection. Use allow/deny lists for request restrictions.
- The compatibility field `p_success` holds the expected normalized score. Only binary labels have a success-frequency interpretation. The profile replaces the hand-set ability curve for these decisions. Online ability updates do not refit the profile. Rebuild it with new scores when workloads, prices or model versions change.
- Price caps reserve the larger of the catalog estimate and predicted historical spend for each candidate. Output and latency estimates still come from the normal predictor and provider speed model.
- Replay assumes all measured arms are available, cold sessions and a neutral spend multiplier. It excludes cache hits, online state, exploration, retries and hedges. It fails if a test prompt cannot be served by the full pool. The format covers text prompts only. Validate agent loops, tools, attachments and live latency separately.

## Reproduce the public comparison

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
| Cost | +0.00119 | 3/5 |
| Balance | −0.00150 | 3/5 |
| Quality | +0.00189 | 4/5 |
| Fast | +0.00233 | 3/5 |

These are development results. The initial split informed the choice to fit relative advantages. Effects were small and varied by fold. The benchmark has no measured latency, and excluding missing cells can bias the sample. Use a fresh evaluation set for deployment decisions.
