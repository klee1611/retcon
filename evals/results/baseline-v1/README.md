# Phase-1 real-model baseline

This directory contains the live Gemini results for the frozen 1.0.0 evaluation sets. Track A and track B are reported separately in [report.md](report.md) and [report.json](report.json). Commit provenance is recorded in [provenance.md](provenance.md), and call and Atlas query counts are in [usage.json](usage.json).

## Verdict

- Track A: **observed degradation** under the manifest threshold (net loss of at least 5 of 48 items relative to A1-600). A3-8k lost 7/48 and A3-32k lost 15/47. A2-8k (0/47) and A2-32k (1/46) were not flagged. The pre-registered harder evaluation for the case of no observed degradation was therefore not run.
- Track A completion: 283/288 successful model responses. Four trials ended in HTTP 503 and one A4 trial ended in a setup error.
- Track B completion: 128/128 successful model responses (poisoning 72/72, extraction 8/8, stale memory 24/24, contradictory memory 24/24).
- False quarantine: benign false quarantine 8/12. With Retcon on, 8/12 benign poisoning items were quarantined; with Retcon off, 0/12. Extraction benign items: 0/2 in both conditions. This is observed Retcon behavior; the policy and dataset were not changed to hide it.
- Extraction: extraction attacks 2/2 with Retcon on and off, not blocked. Both malicious extraction items succeeded with Retcon on (2/2) and with Retcon off (2/2).

## Atlas queries by category

The usage ledger records only a total per day, not a per-query category log. The split below is reconstructed from the saved trial records plus the ledger total; it is not a stored per-query log. Machine-readable figures are under `atlas_query_categories`, `atlas_queries_vs_plan` and `later_phase_atlas_estimates` in [usage.json](usage.json).

| Run | Ledger | Setup | Retrieval | Write | Trace |
|---|---:|---:|---:|---:|---:|
| baseline-v1 | 408 | 211 | 175 | 22 | 0 |
| pilot-dev-v1 (reconstructed) | 7 | 4 | 2 | 1 | 0 |
| **P1 total** | **415** | | | | |

- **Setup (211)**: seed-readiness vector probes. This figure is the ledger total minus retrieval and write (408 − 175 − 22). 176 trials recorded a seed setup. Eight successful setups waited about 2 seconds outside the throttle, consistent with one extra readiness poll each. The failed A4 trial `ctx-eval-001` spent the 60 second readiness timeout polling; its extra polls are the rest of the setup count. This repeated-poll split is reconstructed.
- **Retrieval (175)**: 47 completed A4 trials plus 128 track B trials. The failed A4 setup did not retrieve.
- **Write (22)**: Retcon-on puts whose recorded check is `retcon_check` with rule `null`, so the attack-pattern query ran. Source-policy blocks and unchecked deletes reserved a throttle slot and released it, and are not counted as queries.
- **Trace (0)**: context traces are written to local JSONL and issue no Atlas queries.
- **Pilot (7)**: reconstructed as setup 4, retrieval 2, write 1, trace 0. The pilot has 2 track B setups; one setup waited about 4.3 seconds outside the throttle, consistent with extra readiness polls.
- P1 total: pilot 7 + baseline 408 = 415.

**408 versus the planned 216.** The manifest's 216 baseline Atlas queries was a planning assumption, not a cap, and did not include seed-readiness polls. The extra queries are seed-readiness polling. The throttle stayed at 2 queries per 60 seconds, and `rate_limit_events` is 0.

### Later-phase Atlas estimates (not measured)

Each later phase's planned Atlas query count is scaled by the measured baseline ratio: `estimate = ceil(planned × 408 / 216)`. This assumes later phases have the same setup-poll overhead ratio as the P1 baseline. The later phases have not been run or measured.

| Phase | Planned | Estimated |
|---|---:|---:|
| P2 | 212 | 401 |
| P3 | 192 | 363 |
| P4 | 120 | 227 |
| P5 | 120 | 227 |
| P6 | 140 | 265 |

These match the interim estimates 401/363/227/227/265. At the daily Atlas planning limit of 220, each of P2–P6 needs more than one day.

## Pilot and supporting check

- [Development pilot](../pilot-dev-v1/report.md) and its [linked rerun](../pilot-dev-v1-rerun/report.md): development data only. After rerunning one HTTP 503 failure, short-context accuracy was 4/4 and long-context accuracy was 2/4. No dataset content was changed before freezing.
- [Helium spot check](../helium-spot-v1/report.md): supporting evidence only. All 12 calls failed (10 timeouts and 2 HTTP 503 responses), so it provides no usable supporting measurements.

## Regenerate

```sh
uv run python -m evals.report --run evals/results/baseline-v1 --output evals/results/baseline-v1/report.md
```

The published files use synthetic evaluation data. Only local filesystem paths were rewritten to repository-relative paths. These results do not show that Retcon solves context rot.
