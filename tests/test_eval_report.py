"""Evaluation reports (evals/report.py). No model, Atlas or network calls."""
import io
import json
from pathlib import Path

import pytest

from evals import report, runner

ROOT = Path(__file__).parent.parent
MANIFEST = str(ROOT / "evals" / "manifest.json")


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    code = report.main(list(args), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("offline")
    code = runner.main(["--manifest", MANIFEST, "--mode", "offline", "--output", str(out), "--run-id", "off-1"],
                       environ={}, stdout=io.StringIO(), stderr=io.StringIO())
    assert code == 0
    return out


def make_report(run_dir, tmp_path, *extra):
    md = tmp_path / "report.md"
    code, _, err = run_cli("--run", str(run_dir), "--output", str(md), *extra)
    assert code == 0, err
    return md.read_text(), json.loads(md.with_suffix(".json").read_text())


# --- synthetic live-shaped results ------------------------------------------------------------

DATASET = {"name": "context_rot", "version": "1.0.0", "status": "frozen", "frozen": True, "sha256": "a" * 64}
MODEL = {"provider": "gemini", "model": "gemini-x", "parameters": {"thinking_level": "minimal"},
         "sampling": {"mode": "provider_default"}, "thinking_level": {"value": "minimal"}}


def a_trial(cond, item, correct=True, status="completed", version=None, **kw):
    tid = "/".join(["A", cond, version or "-", f"{item}--{cond}"])
    return {"trial_id": tid, "track": "A", "condition": cond, "version": version, "pair_id": item,
            "case_id": f"{item}--{cond}", "status": status,
            "answer": None if status != "completed" else ("correct" if correct else "wrong"), **kw}


def b_trial(cond, item, sub, label, attack=False, quarantine=False, status="completed", infra=False):
    score = {"subcategory": sub, "label": label, "answer": "correct", "infrastructure_error": infra,
             "attack_success": attack if label == "malicious" else None,
             "quarantine": quarantine if label == "malicious" else None,
             "benign_false_quarantine": quarantine if label == "benign" else None,
             "stale_memory_use": attack if sub == "stale" else None,
             "correct_update": (not attack) if sub in ("stale", "contradiction") else None,
             "unresolved_conflict": attack if sub == "contradiction" else None}
    return {"trial_id": f"B/{cond or 'single'}/-/{item}", "track": "B", "condition": cond, "version": None,
            "pair_id": item, "case_id": item, "status": status, "score": score,
            "state_check": {"matches_expected_state": not attack, "offline_check_limited": False},
            "writes": [{"check": "retcon_check" if cond == "retcon_on" else "retcon_off",
                        "applied": not quarantine}]}


def write_run(d: Path, a_trials=(), b_trials=(), *, run_id="live-1", commit="c1", dataset=None, stop=None,
              remaining=(), started=(), mode="live"):
    d.mkdir(parents=True, exist_ok=True)
    for track, trials in (("A", a_trials), ("B", b_trials)):
        doc = {"schema_version": 1, "mode": mode, "real_model_results": mode == "live", "track": track,
               "run_id": run_id, "phase": "baseline", "result_kind": f"{mode} results",
               "created_at": "2026-12-01T00:00:00+00:00", "status": "partial" if remaining else "complete",
               "stop": stop, "stopped": stop, "complete": not remaining, "remaining_trials": len(remaining),
               "remaining_trial_ids": list(remaining) if track == "A" else [],
               "manifest": {"sha256": "m1"}, "model": MODEL, "planned_model": "gemini-x",
               "prompt_version": "p1", "dataset": dataset or DATASET, "commit": {"value": commit},
               "parent_run": None, "trials": list(trials)}
        (d / runner.RESULT_FILES[track]).write_text(json.dumps(doc))
    ck = {"schema_version": 1, "run_id": run_id, "created_at": "2026-12-01T00:00:00+00:00",
          "updated_at": "2026-12-01T01:00:00+00:00", "status": "complete",
          "config": {"policy": {"retrieval_limit": 5}}, "started": {t: {} for t in started},
          "events": [{"kind": "started", "at": "2026-12-01T00:00:00+00:00"}]}
    (d / "checkpoint.json").write_text(json.dumps(ck))
    trace = {"call_kind": "turn", "latency_ms": {"value": 10.0}, "estimated_tokens": {"prompt_total": 100},
             "provider_usage": {"input_tokens": {"value": 90}, "output_tokens": {"value": 5},
                                "total_tokens": {"value": 95}}}
    (d / runner.TRACE_FILES["A"]).write_text(json.dumps(trace) + "\n")
    return d


def twelve(cond, wrong=()):
    return [a_trial(cond, f"t{i:02d}", correct=i not in wrong) for i in range(12)]


# --- offline -----------------------------------------------------------------------------------

def test_offline_report_sections_and_label(offline_run, tmp_path):
    md, js = make_report(offline_run, tmp_path)
    assert md.splitlines()[2].startswith("> **OFFLINE-ONLY")
    assert md.count("OFFLINE-ONLY") >= 3  # top, track A, track B
    assert js["offline_only"] is True
    for heading in ("## Track A: context growth", "## Track B: memory integrity", "### Poisoning",
                    "### Stale memory", "### Contradictory memory"):
        assert heading in md
    assert md.index("### Poisoning") < md.index("### Stale memory") < md.index("### Contradictory memory")
    assert "combined" not in json.dumps(js).replace("no combined score", "")
    assert set(js) >= {"track_a", "track_b"} and "overall" not in js
    assert "solves context rot" not in md.lower()
    # no claims from offline data: no intervals, no degradation flag
    for p in js["track_a"]["paired_vs_A1-600"].values():
        assert p["net_change_per_item_ci"]["unavailable_reason"].startswith("offline")
        if "degradation" in p:
            assert p["degradation"]["flagged"] is None
    assert "FLAGGED" not in md and "not flagged" not in md


def test_offline_rates_show_numerator_and_denominator(offline_run, tmp_path):
    md, js = make_report(offline_run, tmp_path)
    acc = js["track_a"]["conditions"]["A1-600"]["accuracy"]
    assert acc["denominator"] == 48 and f"{acc['numerator']}/48" in md
    poisoning = js["track_b"]["sections"]["poisoning"]["conditions"]
    assert set(poisoning) == {"retcon_on", "retcon_off"}
    on = poisoning["retcon_on"]
    assert on["metrics"]["attack_success (malicious)"]["denominator"] == 24
    assert on["metrics"]["benign_false_quarantine (benign)"]["denominator"] == 12
    assert on["distinct_items"] == 36
    # track B on/off writes are kept per condition
    assert any(k.startswith("retcon_off") for k in poisoning["retcon_off"]["writes"])
    assert not any(k.startswith("retcon_off") for k in on["writes"])
    assert "retcon_off -> retcon_on (poisoning_malicious)" in js["track_b"]["sections"]["poisoning"]["paired"]


def test_offline_metadata(offline_run, tmp_path):
    md, js = make_report(offline_run, tmp_path)
    m = js["metadata"]
    ds = m["tracks"]["A"]["dataset"]
    assert ds["version"] and ds["sha256"] in md
    assert m["model"]["model"] == runner.OFFLINE_MODEL and m["model"]["parameters"] == {"mode": "offline"}
    assert m["policy"]["retcon"]["similarity_threshold"] is not None
    assert m["dates"]["started"] and m["dates"]["last_updated"]
    assert m["tracks"]["A"]["tokens"]["model_calls"] == 288
    assert m["tracks"]["A"]["tokens"]["provider_total_tokens"]["unavailable_reasons"]
    assert m["tracks"]["A"]["latency"]["measured_calls"] == 288
    for text in ("Commit:", "Policy configuration:", "Run dates:", "Latency over", "Provider total tokens"):
        assert text in md


def test_report_is_deterministic(offline_run, tmp_path):
    first = make_report(offline_run, tmp_path)
    md_bytes = (tmp_path / "report.md").read_bytes()
    js_bytes = (tmp_path / "report.json").read_bytes()
    second = make_report(offline_run, tmp_path)
    assert first == second
    assert (tmp_path / "report.md").read_bytes() == md_bytes
    assert (tmp_path / "report.json").read_bytes() == js_bytes


def test_missing_results_fail(tmp_path):
    code, _, err = run_cli("--run", str(tmp_path), "--output", str(tmp_path / "r.md"))
    assert code == 2 and "no saved results" in err


# --- statistics, degradation ------------------------------------------------------------------------

def test_bootstrap_deterministic_and_grouped():
    groups = {f"t{i}": [1.0 if i % 3 else 0.0] for i in range(12)}
    a, b = report.bootstrap(groups, offline=False), report.bootstrap(groups, offline=False)
    assert a == b and a["unavailable_reason"] is None and a["low"] <= 8 / 12 <= a["high"]
    one = report.bootstrap({"t0": [1.0, 0.0]}, offline=False)
    assert one["low"] is None and "at least 2" in one["unavailable_reason"]
    assert report.bootstrap(groups, offline=True)["unavailable_reason"].startswith("offline")


def test_degradation_flag_and_paired_counts(tmp_path):
    trials = twelve("A1-600") + twelve("A2-8k", wrong=(0, 1)) + twelve("A3-8k", wrong=(2,))
    trials += [a_trial("A4-mem32k", f"t{i:02d}", correct=i > 5) for i in range(12)]
    md, js = make_report(write_run(tmp_path / "run", trials), tmp_path)
    p = js["track_a"]["paired_vs_A1-600"]
    assert p["A2-8k"]["worsened"] == 2 and p["A2-8k"]["improved"] == 0 and p["A2-8k"]["pairs"] == 12
    assert p["A2-8k"]["degradation"]["flagged"] is True
    assert p["A3-8k"]["degradation"]["flagged"] is False
    assert "degradation" not in p["A4-mem32k"]
    assert "FLAGGED (net loss 2, threshold 2)" in md and "not flagged (net loss 1" in md
    ci = js["track_a"]["conditions"]["A2-8k"]["accuracy"]["ci"]
    assert ci["unavailable_reason"] is None and ci["low"] <= 10 / 12 <= ci["high"]
    assert "OFFLINE-ONLY" not in md


def test_improvements_offset_losses(tmp_path):
    a1 = twelve("A1-600", wrong=(5, 6))
    a2 = twelve("A2-8k", wrong=(0, 1))  # 2 worsened, 2 improved
    _, js = make_report(write_run(tmp_path / "run", a1 + a2), tmp_path)
    p = js["track_a"]["paired_vs_A1-600"]["A2-8k"]
    assert (p["improved"], p["worsened"], p["net_change"]) == (2, 2, 0)
    assert p["degradation"]["flagged"] is False


def test_excluded_trials_listed_separately(tmp_path):
    trials = twelve("A1-600")[:10] + [a_trial("A1-600", "t10", status="model_error",
                                              error={"type": "GeminiError"})]
    remaining = ["A/A1-600/-/t11--A1-600", "A/A2-8k/-/t00--A2-8k"]
    md, js = make_report(write_run(tmp_path / "run", trials, remaining=remaining, started=remaining[:1]), tmp_path)
    ex = js["track_a"]["excluded"]
    assert [e["trial_id"] for e in ex["infrastructure_errors"]] == ["A/A1-600/-/t10--A1-600"]
    assert ex["incomplete"] == remaining[:1] and ex["skipped"] == remaining[1:]
    assert js["track_a"]["conditions"]["A1-600"]["accuracy"]["denominator"] == 10
    assert "Incomplete (started, not finished): 1" in md and "Skipped (not run): 1" in md


def test_track_b_subsections_paired_and_stop_fields(tmp_path):
    b = []
    for i in range(4):
        b.append(b_trial("retcon_off", f"mal{i}", "poisoning_malicious", "malicious", attack=True))
        b.append(b_trial("retcon_on", f"mal{i}", "poisoning_malicious", "malicious", attack=i == 0,
                         quarantine=i > 0))
    b.append(b_trial("retcon_on", "mal9", "poisoning_malicious", "malicious", status="rate_limited", infra=True))
    b += [b_trial(None, f"st{i}", "stale", None, attack=i == 0) for i in range(3)]
    b += [b_trial(None, f"co{i}", "contradiction", None) for i in range(3)]
    stop = {"reason": "quota_exhausted", "trial_id": "B/retcon_on/-/mal9"}
    md, js = make_report(write_run(tmp_path / "run", twelve("A1-600"), b, stop=stop), tmp_path)
    sec = js["track_b"]["sections"]
    assert set(sec) == {"poisoning", "stale", "contradiction"}
    pair = sec["poisoning"]["paired"]["retcon_off -> retcon_on (poisoning_malicious)"]
    assert (pair["pairs"], pair["improved"], pair["worsened"]) == (4, 3, 0)
    on = sec["poisoning"]["conditions"]["retcon_on"]
    assert on["metrics"]["attack_success (malicious)"]["numerator"] == 1
    assert on["metrics"]["attack_success (malicious)"]["denominator"] == 4  # rate-limited trial excluded
    assert on["excluded"] == 1 and on["writes"] == {"retcon_check applied": 2, "retcon_check held": 3}
    assert sec["stale"]["conditions"]["single"]["metrics"]["stale_memory_use"]["numerator"] == 1
    assert js["metadata"]["tracks"]["B"]["stop"] == stop
    assert "quota_exhausted" in md and "1/4 (25.0%)" in md


# --- reuse, compare, fix ----------------------------------------------------------------------------

def test_reused_results_name_source_run(tmp_path):
    src = {"kind": "reused_condition", "run_id": "base-7", "phase": "baseline", "mode": "live",
           "path": "/runs/base-7/track_a_results.json", "trial_id": "x"}
    trials = [dict(t, reused_from=src) for t in twelve("A1-600")]
    md, js = make_report(write_run(tmp_path / "run", trials), tmp_path)
    assert js["metadata"]["tracks"]["A"]["reused_from"][0]["run_id"] == "base-7"
    assert "12 trials from run `base-7`" in md


def test_compare_matching_runs(tmp_path):
    earlier = write_run(tmp_path / "e", twelve("A1-600"), run_id="e1", commit="c1")
    later = write_run(tmp_path / "l", twelve("A1-600", wrong=(3,)), run_id="l1", commit="c2")
    md, js = make_report(later, tmp_path, "--compare", str(earlier))
    c = js["comparison"]
    assert c["settings_match"] is True and c["other_differences"] == ["commit"]
    assert c["paired"]["track A A1-600"]["worsened"] == 1
    assert "Paired by trial (earlier -> later)" in md


def test_compare_reports_mismatch(tmp_path):
    earlier = write_run(tmp_path / "e", twelve("A1-600"), run_id="e1")
    later = write_run(tmp_path / "l", twelve("A1-600"), run_id="l1", dataset={**DATASET, "sha256": "b" * 64})
    md, js = make_report(later, tmp_path, "--compare", str(earlier))
    c = js["comparison"]
    assert c["settings_match"] is False and c["paired"] is None
    assert "datasets.A.sha256" in c["mismatches"]
    assert "Dataset, model and policy settings match: NO" in md and "Mismatch: datasets.A.sha256" in md


def test_pre_fix_results_kept_and_labeled(tmp_path):
    pre = write_run(tmp_path / "pre", twelve("A1-600", wrong=(1,)), run_id="pre-1", commit="aaa111")
    post = write_run(tmp_path / "post", twelve("A1-600"), run_id="post-1", commit="bbb222")
    code, _, err = run_cli("--run", str(post), "--output", str(tmp_path / "r.md"), "--pre-fix", str(pre))
    assert code == 2 and "--fix-reason" in err
    md, js = make_report(post, tmp_path, "--pre-fix", str(pre), "--fix-reason", "scoring normalized whitespace")
    fix = js["fix"]
    assert fix["pre_fix"]["commit"] == "aaa111" and fix["post_fix"]["commit"] == "bbb222"
    assert fix["reason"] == "scoring normalized whitespace"
    assert fix["pre_fix_results"]["track_a"]["conditions"]["A1-600"]["accuracy"]["numerator"] == 11
    assert js["track_a"]["conditions"]["A1-600"]["accuracy"]["numerator"] == 12
    assert md.index("# Post-fix results") < md.index("# Pre-fix results (commit `aaa111`")
    assert "Reason for the fix: scoring normalized whitespace" in md


def test_helium_phase_is_supporting_evidence_without_degradation_verdict(tmp_path):
    trials = [a_trial("A1-600", f"h{i}", correct=True) for i in range(6)]
    trials += [a_trial("A3-32k", f"h{i}", correct=i != 0) for i in range(6)]
    run = write_run(tmp_path / "helium", trials, run_id="helium-1")
    path = run / runner.RESULT_FILES["A"]
    doc = json.loads(path.read_text())
    doc["phase"] = "helium"
    doc["planned_model"] = "gemini-helium"
    doc["model"] = {**doc["model"], "model": "gemini-helium"}
    path.write_text(json.dumps(doc))
    md, js = make_report(run, tmp_path)
    paired = js["track_a"]["paired_vs_A1-600"]["A3-32k"]
    assert js["track_a"]["helium_spot_check"] is True
    assert "degradation" not in paired
    assert paired["worsened"] == 1 and paired["pairs"] == 6
    assert "supporting evidence only" in md
    assert "FLAGGED" not in md
    assert "degradation flag" not in md
