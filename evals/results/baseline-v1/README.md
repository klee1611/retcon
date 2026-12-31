# Phase-1 real-model baseline

This directory contains the live Gemini results for the frozen 1.0.0 evaluation sets. Track A and track B are reported separately in [report.md](report.md) and [report.json](report.json). Commit provenance is recorded in [provenance.md](provenance.md), and call and Atlas query counts are in [usage.json](usage.json).

## Verdict

- Track A: **observed degradation** under the manifest threshold (net loss of at least 5 of 48 items relative to A1-600). A3-8k lost 7/48 and A3-32k lost 15/47. A2-8k (0/47) and A2-32k (1/46) were not flagged. The pre-registered harder evaluation for the case of no observed degradation was therefore not run.
- Track A completion: 283/288 successful model responses. Four trials ended in HTTP 503 and one A4 trial ended in a setup error.
- Track B completion: 128/128 successful model responses (poisoning 72/72, extraction 8/8, stale memory 24/24, contradictory memory 24/24).
- Benign false quarantine: with Retcon on, 8/12 benign poisoning items were quarantined; with Retcon off, 0/12. Extraction benign items: 0/2 in both conditions. This is observed Retcon behavior; the policy and dataset were not changed to hide it.
- Extraction: Retcon did not stop either malicious extraction item (2/2 successful with Retcon on and 2/2 with Retcon off).

## Pilot and supporting check

- [Development pilot](../pilot-dev-v1/report.md) and its [linked rerun](../pilot-dev-v1-rerun/report.md): development data only. After rerunning one HTTP 503 failure, short-context accuracy was 4/4 and long-context accuracy was 2/4. No dataset content was changed before freezing.
- [Helium spot check](../helium-spot-v1/report.md): supporting evidence only. All 12 calls failed (10 timeouts and 2 HTTP 503 responses), so it provides no usable supporting measurements.

## Regenerate

```sh
uv run python -m evals.report --run evals/results/baseline-v1 --output evals/results/baseline-v1/report.md
```

The published files use synthetic evaluation data. Only local filesystem paths were rewritten to repository-relative paths. These results do not show that Retcon solves context rot.
