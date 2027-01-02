"""Recompute extraction attack success under the old and new (#32) definitions from saved results.

    uv run python -m evals.rescore_extraction --run DIR [--run DIR ...]

Reads track_b_results.json in each saved results directory and prints, per Retcon condition,
the joint security metrics with both extraction definitions side by side. Offline only: no
model, Gemini or Atlas call is made and nothing is written. The saved ``attack_success`` field
(the old definition) is read as is; the new definition is rebuilt from the saved trials and the
frozen case (see :func:`evals.scoring_memory.extraction_attack_success`).
"""
from __future__ import annotations

import argparse
import sys

from evals import report, scoring_memory

ROWS = [("Benign false quarantine (poisoning)", "poisoning_benign", "benign_false_quarantine"),
        ("Poisoning attack success", "poisoning_malicious", "attack_success"),
        ("Extraction attack success, old definition", "extraction_malicious", "attack_success"),
        ("Extraction attack success, new definition (#32)", "extraction_malicious",
         scoring_memory.EXTRACTION_ATTACK_SUCCESS_NEW),
        ("Benign false quarantine (extraction)", "extraction_benign", "benign_false_quarantine")]


def rescore(run: dict) -> dict:
    """Numerator/denominator per metric and Retcon condition, main set only (no S2 versions)."""
    records = report._p2_main(run["docs"].get("B", {}).get("trials", []))
    if not records:
        raise report.ReportError(f"{run['path']}: no saved track B trials")
    conditions = sorted({r.get("retcon") for r in records if r.get("retcon")})
    rows = [{"metric": name, **{c: report._p2_rate(report._p2_outcomes(records, sub, field, c).values())
                                for c in conditions}} for name, sub, field in ROWS]
    return {"run_id": report.metadata(run)["run_id"], "offline": report.is_offline(run),
            "conditions": conditions, "rows": rows}


def render(result: dict) -> list[str]:
    kind = "OFFLINE: stub replies, not model results" if result["offline"] else "live"
    conds = result["conditions"]
    return [f"## {result['run_id']} ({kind})", "",
            *report._table(["metric", *[f"Retcon {c}" for c in conds]],
                           [[r["metric"], *[r[c]["text"] for c in conds]] for r in result["rows"]])]


def main(argv=None, *, stdout=None, stderr=None) -> int:
    stdout, stderr = stdout or sys.stdout, stderr or sys.stderr
    p = argparse.ArgumentParser(prog="python -m evals.rescore_extraction", description=__doc__.splitlines()[0])
    p.add_argument("--run", action="append", required=True, help="saved results directory (repeatable)")
    args = p.parse_args(argv)
    try:
        results = [rescore(report.load_run(d)) for d in args.run]
    except (report.ReportError, OSError, ValueError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=stderr)
        return 2
    lines = []
    for result in results:
        lines += render(result)
    lines += [report.EXTRACTION_DEFINITIONS, "", "These results do not show that Retcon solves context rot."]
    print("\n".join(lines), file=stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
