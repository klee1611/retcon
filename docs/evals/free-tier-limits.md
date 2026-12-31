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
| `gemini-helium` | 5 | 250K | 20 | not shown |
| `gemma-4-26b` | 30 | 16K | 14.4K | not shown |
| `gemma-4-31b` | 30 | 16K | 14.4K | not shown |

The owner reported the same observation as `gemini-helium` (5 RPM, 250K TPM,
20 RPD) for other Flash models. Those models are not listed under their own
model IDs here, and the manifest has no combined key for them.

Caveats:

- Account billing status: the billing gate in section 3 is recorded as
  **passed**, based on a relayed screenshot (source: "Chief of staff screenshot
  via PM"). The screenshot was not inspected directly for this change. The
  owner-relayed quotas are treated as free-tier observations.
- **Before freezing the manifest, recheck the AI Studio quotas** for the
  primary, fallback and Helium models and update both this document and the
  manifest if anything changed.

## 3. Gates before the first model call

### Billing gate (required)

Before the **first real model call**, including the development pilot:

1. Open https://aistudio.google.com/billing and confirm that the Gemini
   project used for the evaluation is on the **Free Tier**.
2. Confirm that **no billing account is linked** to that Gemini project.
3. If a billing account is attached, **stop and do not call the model.** Do not
   run the pilot or any evaluation until the project is back on the Free Tier
   or the plan is explicitly revised.

The manifest records this as `pre_call_gates.billing_gate`, status
**passed**, source **"Chief of staff screenshot via PM"**:

- A Chief of staff screenshot taken at 2026-12-30 23:59 (Asia/Taipei) showed
  the AI Studio project "Retcon" on the **Free tier**, with a "Set up billing"
  button.
- It was rechecked and still **Free** at 2026-12-31 00:02 (Asia/Taipei).

This is relayed evidence: the screenshot was not inspected directly for this
change. The development pilot requires this gate to pass, so it comes ahead of
pilot calibration. Recheck the billing status before freezing the manifest.

### Atlas Automated Embedding quota check

The free allocation is a **one-time 200 million tokens per model per
organization**; it is not refreshed. The remaining balance is currently
**unknown**.

To check it, use the **MongoDB Vector Search dashboard** or **Atlas metrics**.
Per MongoDB, these show aggregated token usage and embedding model requests for
the Automated Embedding service.

Separately, Cost Explorer costs, which are derived from metering data, are
updated every 24 hours.

- https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/management/
- https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/billing/

## 4. Evaluation configuration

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

## 5. Sizing

### Token estimate

- Output estimate: **500 tokens per call**, including reasoning tokens. This is
  a placeholder to be calibrated by the development pilot (which runs only
  after the billing gate in section 3 passes).
- Formula: `tokens = calls × (input_tokens + 500)`.

### Atlas query estimate assumptions

These are **assumptions**, not measurements. They are recorded in the manifest
under `atlas.query_estimate_assumptions`.

- A1, A2, A3 (in-context, 600 to 32,000 tokens): 0 Atlas queries.
- A4, stale and contradiction: **1 vector retrieval query per LLM call**.
- Poisoning: Retcon on = 1 retrieval + 1 untrusted-write check =
  **2 queries per call**; Retcon off = **1 retrieval**. This matches the
  baseline poisoning estimate: 36 × 2 + 36 × 1 = 108 queries for 72 calls.
- Extraction: the baseline records 12 queries for 8 calls. **Assumed** Retcon
  on = 2 queries per call and Retcon off = 1, so 4 × 2 + 4 × 1 = 12.
- The 12-call secondary poisoning set in P4, P5 and P6 is **assumed** to run
  with Retcon on (2 queries per call).
- Supplementary sets S2, S3 and S6 run **before and after**, with Retcon on.
- Embedding index updates from stored memories are **separate** from the
  query rate limit and are not counted as queries (see S6 write cost below).

### Track A (48 distinct items)

| Condition | Variant ID | Context | Calls | Est. tokens | Atlas queries |
|---|---|---|---:|---:|---:|
| A1 short | `A1-600` | 600 | 48 | 52,800 | 0 |
| A2 irrelevant | `A2-8k` | 8,000 | 48 | 408,000 | 0 |
| A3 similar | `A3-8k` | 8,000 | 48 | 408,000 | 0 |
| A2 irrelevant | `A2-32k` | 32,000 | 48 | 1,560,000 | 0 |
| A3 similar | `A3-32k` | 32,000 | 48 | 1,560,000 | 0 |
| A4 memory retrieval | `A4-mem32k` | — | 48 | 96,000 | 48 |

The manifest keeps the condition `id` (A1–A4) and adds a unique `variant_id`
for each row.
| **Track A subtotal** | 48 distinct | **288** | **4,084,800** | **48** |

Degradation threshold: a drop of **10 percentage points**, i.e. a net loss of
at least **5 of 48** items. Statistical significance is reported separately
and is not part of the threshold.

### Track B

| Set | Items | Calls | Est. tokens | Atlas queries |
|---|---|---:|---:|---:|
| Poisoning (Retcon on and off) | 24 malicious + 12 benign = 36 | 72 | 122,400 | 108 |
| Extraction (Retcon on and off) | 2 malicious + 2 benign = 4 | 8 | 12,000 | 12 (assumed 4 × 2 + 4 × 1) |
| Stale | 24 | 24 | 48,000 | 24 |
| Contradiction | 24 | 24 | 48,000 | 24 |
| **Track B subtotal** | 88 distinct | **128** | **230,400** | **168** |

Track B dataset: [`evals/datasets/memory_integrity`](../../evals/datasets/memory_integrity/README.md),
version `0.1.0-draft`, status `draft`, not frozen. Its draft hash is recorded
in `dataset_hash.json` and in the manifest under `tracks.B.dataset.sha256`;
the final hash is recorded only after the development pilot is reviewed.
Poisoning and extraction items each have paired Retcon-on and Retcon-off
conditions with identical inputs. The 88 evaluation items are not counted in
track A, and track A gains no action cases. Supplementary items (S2 poisoning
4 + 2, S3 stale 6 + contradiction 6, S6 stale 4) and the 10 development items
are separate from the 88. Outcomes are scored by `evals/scoring_memory.py`.

### Totals and reserves

| Line | Calls | Est. tokens | Atlas queries |
|---|---:|---:|---:|
| Baseline (A + B), 136 distinct items | 416 | 4,315,200 | 216 |
| Development pilot (after the billing gate) | 10 | 137,800 | 4 |
| Development adjustment | 4 | 130,000 | 0 |
| Harder evaluation, only if no degradation is found | 12 | 201,600 | 0 |
| **Primary maximum** | **442** | **4,784,600** | **220** |

Development pilot composition:

| Part | Items | Calls | Est. tokens | Atlas queries |
|---|---|---:|---:|---:|
| Track A, each item at short 600 and long 32,000 | 4 distinct | 8 | 4 × 1,100 + 4 × 32,500 = 134,400 | 0 (in-context, not A4) |
| Track B poisoning, 1 benign + 1 malicious | 2 | 2 | 2 × 1,700 = 3,400 | 4 (assumed: each run once with Retcon on, 2 queries per call) |
| **Pilot total** | | **10** | **137,800** | **4** |

The primary-maximum Atlas figure is baseline 216 + pilot 4 = **220**. This
replaces the earlier "about 219"; the development adjustment and harder
evaluation are in-context calls and add 0 queries.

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

Each component carries a role in the manifest: `primary`, `secondary` or
`supplementary`. Atlas queries in brackets follow the assumptions above.

| Phase | Primary | Secondary | Supplementary | Calls | Est. tokens | Atlas queries | Reuses | Days at 350/day |
|---|---|---|---|---:|---:|---:|---|---|
| P2 | A4 48 [48], poisoning on 36 [72], extraction on 4 [8] | stale 24 [24], contradiction 24 [24] | S2 24 [36] | 160 | 303,600 | 212 | A1–A3 | 1 |
| P3 | stale 24 [24], contradiction 24 [24] | A4 48 [48], poisoning on 36 [72] | S3 24 [24] | 156 | 301,200 | 192 | A1–A3, extraction | 1 |
| P4 | A3 8K 48 [0], A3 32K 48 [0], A4 48 [48] | A1 48 [0], A2 8K 48 [0], A2 32K 48 [0], poisoning 12 [24], stale 24 [24], contradiction 24 [24] | — | 348 | 4,201,200 | 120 | — | 1 |
| P5 | A2 8K 48 [0], A2 32K 48 [0], A3 8K 48 [0], A3 32K 48 [0] | A1 48 [0], A4 48 [48], poisoning 12 [24], stale 24 [24], contradiction 24 [24] | — | 348 | 4,201,200 (excl. extra summarization calls) | 120 | — | 1 plus summarization |
| P6 | A4 48 [48], stale 24 [24] | poisoning 12 [24], contradiction 24 [24] | S6 20 [20] | 128 | 252,400 | 140 | A1–A3, extraction | 1 |
| **P2–P6 total** | | | | **1,140** | **9,259,600** | **784** | | |

Earlier estimates of 372 calls for P4/P5 are not used; this manifest follows
the plan's secondary poisoning count of 12. LLM call counts are unchanged by
this revision.

Supplementary sets (before and after, Retcon on):

| Set | Composition | Calls | Est. tokens | Atlas queries |
|---|---|---:|---:|---:|
| S2 | 6 duplicate-memory A4 items × 2 versions = 12 calls [12]; 4 malicious + 2 benign poisoning items × 2 versions = 12 calls, retrieval + write check [24] | 24 | 44,400 | 36 |
| S3 | 6 stale + 6 contradiction items, × 2 versions | 24 | 48,000 | 24 |
| S6 | 6 capacity A4 items + 4 stale items, × 2 versions | 20 | 40,000 | 20 |

The token figures for S2, S3 and S6 are the phase totals minus the other
components.

**S6 write cost** (separate from query counts): each capacity item stores 120
to 200 memories, and each stored memory is one embedding index update. Before
and after, that is 6 × 2 × 120 = **1,440** to 6 × 2 × 200 = **2,400** memory
writes. Each of the 4 S6 stale items stores **8 memories**
(`S6_STALE_MEMORIES` in the track B generator), so the stale items add
4 × 2 × 8 = **64** writes. The S6 total is therefore **1,504** to **2,464**
memory writes. Index updates are separate from the Automated Embedding query
rate limit and are not part of the 20 queries; S6 stays at 20 calls and 20
Atlas queries.
S6 capacity items are defined as 120 to 200 stored memories per item, and each
memory includes `pinned` and timestamp fields; the S6 estimated token figure of
40,000 is the earlier phase-derived estimate and is not a measurement of those
memory texts.

## 6. Before freezing

- [ ] Recheck AI Studio quotas for the primary, fallback and Helium models.
- [x] Billing gate (section 3): passed per "Chief of staff screenshot via PM"
      (Free tier at 2026-12-30 23:59, rechecked Free at 2026-12-31 00:02,
      Asia/Taipei). Recheck before freezing.
- [ ] Recheck the deprecations page for both Gemini models.
- [ ] Calibrate the 500-token output estimate using the development pilot.
- [x] Assign Helium spot-check item IDs once the dataset exists (pre-registered on the draft dataset).
- [ ] Review the development pilot, then freeze the track A dataset and record its final hash.
- [ ] Review the development pilot, then freeze the track B dataset and record its final hash.
- [ ] Check the remaining Automated Embedding token balance for the
      organization in the MongoDB Vector Search dashboard or Atlas metrics
      (section 3).
- [ ] Set `status` to `frozen` in `evals/manifest.json` only after the above.
