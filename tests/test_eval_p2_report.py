"""Phase 2 before-and-after reports (issue #31). Offline fixtures only."""
import io
import json
import shutil
from pathlib import Path

import pytest

from evals import report, runner

ROOT = Path(__file__).parent.parent
MANIFEST = str(ROOT / "evals" / "manifest.json")


def cli(module, *args):
    out, err = io.StringIO(), io.StringIO()
    code = module.main(list(args), environ={}, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("base")
    p2 = tmp_path_factory.mktemp("p2")
    code, _, err = cli(runner, "--manifest", MANIFEST, "--mode", "offline", "--phase", "baseline",
                       "--output", str(base), "--run-id", "baseline-v1")
    assert code == 0, err
    code, _, err = cli(runner, "--manifest", MANIFEST, "--mode", "offline", "--phase", "P2",
                       "--output", str(p2), "--run-id", "p2-off", "--previous", str(base))
    assert code == 0, err
    return base, p2


def generate(run, base, out, *extra):
    code, _, err = cli(report, "--run", str(run), "--compare", str(base), "--output", str(out), *extra)
    assert code == 0, err
    return out.read_text(), json.loads(out.with_suffix(".json").read_text())


def test_phase2_report_sections_and_joint_table(runs, tmp_path):
    base, p2 = runs
    md, summary = generate(p2, base, tmp_path / "report.md")
    section = md[md.index("## Phase 2 before-and-after comparison"):]
    for heading in ("### Joint security metrics", "### Track A", "### Track B", "### Stale memory",
                    "### Contradictory memory", "### Poisoning", "### Extraction",
                    "### S2 supplementary results", "### Visible changes", "### Infrastructure errors"):
        assert heading in section
    assert "OFFLINE-ONLY" in section
    assert "Benign false quarantine (poisoning)" in section
    assert "Poisoning attack success" in section
    assert "Extraction attack success" in section
    assert "duplicate active memories divided by active memories" in section
    assert "reused from baseline-v1" in section
    assert "The frozen evaluation set is reused across phases." in section
    assert "does not show that Retcon solves context rot" in section
    p2s = summary["phase2"]
    assert len(p2s["track_a"]["reused"]) == 240
    assert p2s["track_a"]["reuse_rejected"] == []
    assert all(item["label"] == "reused from baseline-v1" for item in p2s["track_a"]["reused"])
    assert p2s["s2"]["before"]["duplicate_active_memories"] > 0
    assert p2s["s2"]["after"]["duplicate_active_memories"] == 0
    assert p2s["s2"]["after"]["deduplicated"] == p2s["s2"]["before"]["duplicate_active_memories"]
    assert p2s["track_b"]["task_correct_before"]["denominator"] == p2s["track_b"]["task_correct_after"]["denominator"]


def test_phase2_report_is_byte_identical(runs, tmp_path):
    base, p2 = runs
    first_md, first_json = generate(p2, base, tmp_path / "one.md")
    second_md, second_json = generate(p2, base, tmp_path / "two.md")
    assert first_md == second_md
    assert (tmp_path / "one.json").read_bytes() == (tmp_path / "two.json").read_bytes()
    assert first_json["phase2"] == second_json["phase2"]


def test_reuse_rejected_when_inputs_differ(runs, tmp_path):
    base, p2 = runs
    changed = tmp_path / "p2-changed"
    shutil.copytree(p2, changed)
    path = changed / "track_a_results.json"
    doc = json.loads(path.read_text())
    target = next(r for r in doc["trials"] if r.get("reused_from"))
    target["input_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    md, summary = generate(changed, base, tmp_path / "report.md")
    rejected = summary["phase2"]["track_a"]["reuse_rejected"]
    assert len(rejected) == 1
    assert "input_sha256 differs" in rejected[0]["problems"]
    assert "Reuse rejected: 1" in md


def test_pre_fix_section_is_preserved(runs, tmp_path):
    base, p2 = runs
    md, summary = generate(p2, base, tmp_path / "report.md", "--pre-fix", str(base),
                           "--fix-reason", "offline fixture")
    assert "Pre-fix results" in md
    assert summary["fix"]["reason"] == "offline fixture"
    assert "## Phase 2 before-and-after comparison" in md
