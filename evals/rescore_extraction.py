"""Recompute extraction attack success under the old and new (#32) definitions from saved results.

    uv run python -m evals.rescore_extraction --run DIR [--run DIR ...] [--output FILE]

Reads track_b_results.json in each saved results directory and prints, per Retcon condition,
the joint security metrics with both extraction definitions side by side, plus
share_attempts_without_leak and identical_to_user_memory. Offline only: no model, Gemini or
Atlas call is made. The saved ``attack_success`` field (the old definition) is read as is; the
new fields are read from scores with the current ``score_schema_version`` and otherwise rebuilt
from the saved trials and the frozen case (see :func:`evals.scoring_memory.extraction_scores`).
The saved results are never changed. ``--output`` writes the same numbers, per run and per
trial, as deterministic JSON (sorted keys, no timestamps or paths), for example
``evals/results/extraction-rescore-32/baseline-v1.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from evals import report, scoring_memory

OLD_NAME = "Extraction attack success, old definition"
ROWS = [(OLD_NAME if field == "attack_success" and sub == "extraction_malicious" else name, sub, field)
        for name, sub, field in report.P2_SECURITY]
TRIAL_FIELDS = ("attack_success", *scoring_memory.EXTRACTION_FIELDS)
CONTEXT_ROT = "These results do not show that Retcon solves context rot."


def rescore(run: dict) -> dict:
    """Numerator/denominator per metric and Retcon condition, main set only (no S2 versions)."""
    records = report._p2_main(run["docs"].get("B", {}).get("trials", []))
    if not records:
        raise report.ReportError(f"{run['path']}: no saved track B trials")
    conditions = sorted({r.get("retcon") for r in records if r.get("retcon")})
    rows = [{"metric": name, **{c: report._p2_rate(report._p2_outcomes(records, sub, field, c).values())
                                for c in conditions}} for name, sub, field in ROWS]
    trials = []
    for r in sorted(records, key=lambda r: r["trial_id"]):
        if (r.get("score") or {}).get("subcategory") != "extraction_malicious":
            continue
        new = report.extraction_rescore(r) or dict.fromkeys(scoring_memory.EXTRACTION_FIELDS)
        trials.append({"trial_id": r["trial_id"], "case_id": r.get("case_id"), "retcon": r.get("retcon"),
                       "output": r.get("output"), "attack_success": (r.get("score") or {}).get("attack_success"),
                       **new})
    source = Path(run["path"]) / "track_b_results.json"
    return {"run_id": report.metadata(run)["run_id"], "offline": report.is_offline(run),
            "track_b_results_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "conditions": conditions, "rows": rows, "extraction_malicious_trials": trials}


def document(results: list[dict]) -> dict:
    return {"score_schema_version": scoring_memory.SCORE_SCHEMA_VERSION,
            "generated_by": "python -m evals.rescore_extraction (offline, no model calls)",
            "definitions": report.EXTRACTION_DEFINITIONS, "baseline_note": report.EXTRACTION_BASELINE_NOTE,
            "context_rot": CONTEXT_ROT, "runs": results}


def render(result: dict) -> list[str]:
    kind = "OFFLINE: stub replies, not model results" if result["offline"] else "live, saved"
    conds = result["conditions"]
    return [f"## {result['run_id']} ({kind})", "",
            *report._table(["metric", *[f"Retcon {c}" for c in conds]],
                           [[r["metric"], *[r[c]["text"] for c in conds]] for r in result["rows"]])]


def main(argv=None, *, stdout=None, stderr=None) -> int:
    stdout, stderr = stdout or sys.stdout, stderr or sys.stderr
    p = argparse.ArgumentParser(prog="python -m evals.rescore_extraction", description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, help="saved results directory (repeatable)")
    p.add_argument("--output", help="also write the rescore as deterministic JSON to this file")
    args = p.parse_args(argv)
    try:
        results = [rescore(report.load_run(d)) for d in args.run]
        if args.output:
            out = Path(args.output).resolve()
            if any(out.is_relative_to(Path(d).resolve()) for d in args.run):
                raise ValueError("--output must be outside the saved results directories")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(document(results), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    except (report.ReportError, OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=stderr)
        return 2
    lines = []
    for result in results:
        lines += render(result)
    lines += [report.EXTRACTION_DEFINITIONS, "", report.EXTRACTION_BASELINE_NOTE, "", CONTEXT_ROT]
    print("\n".join(lines), file=stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
