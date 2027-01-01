# Phase 1 supplementary reruns

Baseline 1.0.0 numbers in `evals/results/baseline-v1/` are unchanged. This note reports the supplementary reruns separately. Track A and track B are reported separately. Nothing here shows that context rot is solved.

## Track A

The five unscored baseline trials were rerun once each with `--rerun-of` baseline-v1 and `--rerun failed`. Each completed on the first attempt, so no retry was used. All five answers were correct.

| item | original status | rerun status | rerun answer |
|---|---|---|---|
| A2-8k ctx-eval-044 | model_error (GeminiError) | completed | correct |
| A2-32k ctx-eval-042 | model_error (GeminiError) | completed | correct |
| A2-32k ctx-eval-046 | model_error (GeminiError) | completed | correct |
| A3-32k ctx-eval-033 | model_error (GeminiError) | completed | correct |
| A4-mem32k ctx-eval-001 | setup_error (SetupError) | completed | correct |

The denominator columns are scored trials out of 48. The correct columns are correct answers over scored trials.

| condition | original denominator | original correct | with reruns denominator | with reruns correct |
|---|---|---|---|---|
| A2-8k | 47/48 | 47/47 | 48/48 | 48/48 |
| A2-32k | 46/48 | 45/46 | 48/48 | 47/48 |
| A3-8k | 48/48 | 41/48 | 48/48 | 41/48 |
| A3-32k | 47/48 | 32/47 | 48/48 | 33/48 |
| A4-mem32k | 47/48 | 30/47 | 48/48 | 31/48 |

Paired net loss against A1-600 with reruns: A2-8k 0/48, A2-32k 1/48, A3-8k 7/48, A3-32k 15/48. A3-8k and A3-32k remain flagged. A4 is not used for the degradation flag.

## Track B

No track B trial was rerun. Baseline track B results are unchanged.

## Helium spot check

The first supplementary attempt used `--rerun-of` helium-spot-v1. Helium has a daily reserve of 0, so that attempt stopped before any model call.

A single fresh Helium run was then executed as a standalone run, NOT a `--rerun-of` run (`checkpoint.json` records `parent_run: null`). It used a 120 second timeout, whereas `helium-spot-v1` used a 30 second timeout, so the two runs are not directly comparable. It is supporting evidence only. The degradation threshold is not applied.

| condition | trials | excluded | correct |
|---|---|---|---|
| A1-600 | 6 | 0 | 6/6 |
| A3-32k | 6 | 2 | 4/4 |

Excluded: A3-32k ctx-eval-005 HTTP 503, and A3-32k ctx-eval-017 timed out after 120s. The spot check is not recorded as no data, because 10 of 12 trials completed.

## Quota

- Gemini flash-lite: 5 calls, all from the daily reserve.
- Gemini Helium: 12 calls on the Helium quota. The blocked rerun attempt made 0 calls.
- Atlas: 4 queries (setup 3, retrieval 1).
