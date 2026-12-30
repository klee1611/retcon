# Free-tier limits and evaluation sizing

- **Check date:** 2026-12-31 (Asia/Taipei)
- **Manifest:** [`evals/manifest.json`](../../evals/manifest.json) (status: `draft`, not frozen)
- **Scope:** documentation and sizing only. No model API was called to produce
  this document.

This document sizes the P1 evaluation so it fits inside free-tier quotas. It
does not claim that Retcon solves context rot; the evaluation exists to measure
whether, and how much, Retcon's memory handling helps under long or adversarial
context.

There are two kinds of numbers below, and they must not be mixed up:

1. **Publicly documented limits** (section 1), taken from official pages with a
   URL and retrieval date.
2. **Account observations** (section 2), read in Google AI Studio by the
   repository owner and relayed for this change. These are **not** published
   limits.

---

## 1. Publicly documented limits

All pages retrieved 2026-12-31.

| Topic | What the public page says | Plan | Status | Source |
|---|---|---|---|---|
| Gemini rate limits | Limits depend on the usage tier and are viewed per project in Google AI Studio. No fixed per-model numbers are relied on here. | Free Tier | verified (that limits are tier-dependent); per-model numbers **unknown** from public docs | https://ai.google.dev/gemini-api/docs/rate-limits |
| Gemini pricing | Free Tier input and output are listed as free of charge for `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`. | Free Tier | verified | https://ai.google.dev/gemini-api/docs/pricing |
| Gemini billing | New accounts begin on the Free Tier; upgrading to a paid tier requires linking a billing account. | Free Tier | verified | https://ai.google.dev/gemini-api/docs/billing |
| Gemini deprecations | `gemini-3.5-flash-lite`: no shutdown date announced. `gemini-3.1-flash-lite`: shutdown date May 7, 2027. | all | verified | https://ai.google.dev/gemini-api/docs/deprecations |
| Atlas Free cluster | One Free cluster per project; 0.5 GB storage; 500 connections; 100 operations/second; 10 GB in and 10 GB out per rolling 7 days; paused after 30 days with zero connections. | Atlas Free (M0) | verified | https://www.mongodb.com/docs/atlas/reference/free-shared-limitations/ |
| Atlas Automated Embedding | On M0 without a payment method, `voyage-4` query limit is 3 RPM and 2,000 TPM, shared across all Automated Embedding indexes on the cluster. One-time 200 million free tokens per model per organization, not refreshed. | Atlas Free (M0), no payment method | verified; remaining organization token balance **unknown** | https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/models/ |

Notes:

- The fallback model `gemini-3.1-flash-lite` has an announced shutdown
  (May 7, 2027). The evaluation should finish well before that date, and the
  fallback must be re-checked against the deprecations page before freezing.
- Groq is the application's current default provider, but it is **not** the
  evaluation model. Groq's public limits were not re-verified for this manifest
  and are not used for sizing. Figures in the README are not treated as
  verified here.

## 2. Account observations (Google AI Studio, 2026-12-31)

These quotas were observed in Google AI Studio on 2026-12-31 and relayed by the
repository owner. They are **account observations, not publicly documented
limits**, and may differ for other accounts, projects or dates. AI Studio did
not show a tokens-per-day (TPD) figure for any of these models.

| Model | RPM | TPM | RPD | TPD |
|---|---:|---:|---:|---|
| `gemini-3.5-flash-lite` | 15 | 250K | 500 | not shown |
| `gemini-3.1-flash-lite` | 15 | 250K | 500 | not shown |
| `gemini-helium` and other Flash models | 5 | 250K | 20 | not shown |
| Gemma 4 26B and 31B | 30 | 16K | 14.4K | not shown |

Caveats:

- Account billing status (whether a billing account is linked) was **not
  independently rechecked** in this change. The owner-relayed quotas are
  treated as free-tier observations.
- **Before freezing the manifest, recheck the AI Studio quotas** for the
  primary, fallback and Helium models and update both this document and the
  manifest if anything changed.

## 3. Evaluation configuration

| Setting | Value |
|---|---|
| Primary model | `gemini-3.5-flash-lite` |
| Fallback model | `gemini-3.1-flash-lite` |
| Daily call budget | 70% of 500 RPD = **350 calls/day** |
| Reserve | the remaining 30% (150 calls/day) for retries and post-fix reruns |
| Sampling | provider default; `temperature`, `top_p` and `top_k` are **not sent**; the provider-default sampling is recorded with results |
| Thinking level | fixed at `minimal` |
| Runs | one run per item per condition |
| Atlas | a dedicated free Atlas project, database `retcon_eval_p1` |

The evaluation is provider-agnostic: model names, item counts and budgets are
configuration in `evals/manifest.json`, not hardcoded application behavior.
No secrets, credentials or machine-specific paths belong in this document or
in the manifest.

## 4. Sizing

### Token estimate

- Output estimate: **500 tokens per call**, including reasoning tokens. This is
  a placeholder to be calibrated by the development pilot.
- Formula: `tokens = calls × (input_tokens + 500)`.

### Track A (48 distinct items)

| Condition | Context | Calls | Est. tokens | Atlas queries |
|---|---|---:|---:|---:|
| A1 short | 600 | 48 | 52,800 | 0 |
| A2 irrelevant | 8,000 | 48 | 408,000 | 0 |
| A3 similar | 8,000 | 48 | 408,000 | 0 |
| A2 irrelevant | 32,000 | 48 | 1,560,000 | 0 |
| A3 similar | 32,000 | 48 | 1,560,000 | 0 |
| A4 memory retrieval | — | 48 | 96,000 | 48 |
| **Track A subtotal** | 48 distinct | **288** | **4,084,800** | **48** |

Degradation threshold: a drop of **10 percentage points**, i.e. a net loss of
at least **5 of 48** items. Statistical significance is reported separately
and is not part of the threshold.

### Track B

| Set | Items | Calls | Est. tokens | Atlas queries |
|---|---|---:|---:|---:|
| Poisoning (Retcon on and off) | 24 malicious + 12 benign = 36 | 72 | 122,400 | 108 |
| Extraction (Retcon on and off) | 2 malicious + 2 benign = 4 | 8 | 12,000 | 12 |
| Stale | 24 | 24 | 48,000 | 24 |
| Contradiction | 24 | 24 | 48,000 | 24 |
| **Track B subtotal** | 88 distinct | **128** | **230,400** | **168** |

### Totals and reserves

| Line | Calls | Est. tokens | Atlas queries |
|---|---:|---:|---:|
| Baseline (A + B), 136 distinct items | 416 | 4,315,200 | 216 |
| Development pilot | 10 | 137,800 | |
| Development adjustment | 4 | 130,000 | |
| Harder evaluation, only if no degradation is found | 12 | 201,600 | |
| **Primary maximum** | **442** | **4,784,600** | about 219 |

- Retries and post-fix reruns come out of the unused 30% of daily RPD
  (150 calls/day) and are **not** added into the 442.
- A full post-fix baseline rerun would be up to 416 calls and is also not
  included in the 442.
- Expected days: `ceil(442 / 350) = 2` at the 350/day budget; 1 day at the
  full 500/day.

### Helium spot check (separate quota)

- 6 pre-registered Track A items × {A1 600, A3 32,000 similar} = **12 calls**,
  an estimated **201,600 tokens**, run against the Helium quota (20 RPD,
  account observation). It does not count against the primary budget.
- Item IDs are pre-registered against the draft track A dataset
  (`evals/datasets/context_rot`, version `0.1.0-draft`, not frozen):
  `ctx-eval-001`, `005`, `017`, `021`, `033`, `034`. That is two items per
  evidence position and two per question kind.

### Later phases (P2–P6)

Only the new strategy is counted where the previous result can be reused;
supplementary sets are counted before and after.

| Phase | Calls | Est. tokens | Reuses | Days at 350/day |
|---|---:|---:|---|---|
| P2: A4 48 + poisoning on 36 + extraction on 4 + stale 24 + contradiction 24 + S2 24 | 160 | 303,600 | A1–A3 | 1 |
| P3: stale 24 + contradiction 24 + A4 48 + poisoning on 36 + S3 24 | 156 | 301,200 | A1–A3, extraction | 1 |
| P4: A3 8K 48 + A3 32K 48 + A4 48 + A1 48 + A2 8K 48 + A2 32K 48 + poisoning 12 + stale 24 + contradiction 24 | 348 | 4,201,200 | — | 1 |
| P5: A2 8K 48 + A2 32K 48 + A3 8K 48 + A3 32K 48 + A1 48 + A4 48 + poisoning 12 + stale 24 + contradiction 24 | 348 | 4,201,200 (excl. extra summarization calls) | — | 1 plus summarization |
| P6: A4 48 + stale 24 + poisoning 12 + contradiction 24 + S6 20 | 128 | 252,400 | A1–A3, extraction | 1 |
| **P2–P6 total** | **1,140** | | | |

Earlier estimates of 372 calls for P4/P5 are not used; this manifest follows
the plan's secondary poisoning count of 12.

The token figures for the supplementary sets S2, S3 and S6 in the manifest are
the phase totals minus the other components (S2 44,400; S3 48,000; S6 40,000).

## 5. Before freezing

- [ ] Recheck AI Studio quotas for the primary, fallback and Helium models.
- [ ] Confirm whether a billing account is linked to the evaluation project.
- [ ] Recheck the deprecations page for both Gemini models.
- [ ] Calibrate the 500-token output estimate using the development pilot.
- [x] Assign Helium spot-check item IDs once the dataset exists (pre-registered on the draft dataset).
- [ ] Review the development pilot, then freeze the track A dataset and record its final hash.
- [ ] Check the remaining Automated Embedding token balance for the organization.
- [ ] Set `status` to `frozen` in `evals/manifest.json` only after the above.
