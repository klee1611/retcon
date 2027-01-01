"""Issue #30: Phase 2 runner configuration, Atlas daily cap, and Gemini reserve. Fakes only."""
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evals import adapters, quota, runner

ROOT = Path(__file__).parent.parent
MANIFEST = str(ROOT / "evals" / "manifest.json")
FAKE_KEY = "AIzaFAKEfakeFAKEfake0123456789abcdefXYZ"
OK = {"candidates": [{"content": {"parts": [{"text": "XX-0000"}]}, "finishReason": "STOP"}]}
ATLAS_ENV = {"GEMINI_API_KEY": FAKE_KEY, "RETCON_DB": adapters.EVAL_DB,
             "MONGODB_URI": "mongodb+srv://u:p@example.invalid/x"}


def cli(*args, environ=None, **kw):
    out, err = io.StringIO(), io.StringIO()
    code = runner.main(["--manifest", MANIFEST, *args], environ=environ if environ is not None else {},
                       stdout=out, stderr=err, **kw)
    return code, out.getvalue(), err.getvalue()


def read(path):
    return json.loads(Path(path).read_text())


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class QueryAtlas(adapters.OfflineMemory):
    """Atlas stand-in that takes one throttled query at the chosen stage."""

    mode = "live"

    def __init__(self, throttle, stage, log):
        super().__init__()
        self.throttle, self.stage, self.log = throttle, stage, log

    def _query(self, category):
        take = getattr(self.throttle, "take", None)
        if callable(take):
            take(category)
        else:
            self.throttle()

    def open_session(self, session_id, *, retcon_enabled):
        self.log.append(("open", session_id))
        super().open_session(session_id, retcon_enabled=retcon_enabled)

    def seed(self, session_id, memories, *, timeout_s):
        if self.stage == "seed" and memories:
            self._query("setup")
            self._query("setup")
        return super().seed(session_id, memories, timeout_s=timeout_s)

    def apply_writes(self, session_id, writes):
        if self.stage == "write" and self._retcon.get(session_id) and any(w["op"] != "delete" for w in writes):
            self._query("write")
            self._query("write")
        return super().apply_writes(session_id, writes)

    def search(self, session_id, query, limit):
        if self.stage == "retrieval":
            self._query("retrieval")
            self._query("retrieval")
        return super().search(session_id, query, limit)


def preload_atlas(state: Path, requests: int, clock: Clock) -> None:
    state.mkdir(parents=True, exist_ok=True)
    day = datetime.fromtimestamp(clock.now, UTC).date().isoformat()
    (state / "usage.json").write_text(json.dumps({
        "schema_version": 1,
        "counters": {"atlas:automated_embedding": {
            "day": day, "timezone": "UTC", "requests": requests, "tokens": 0,
            "exhausted": False, "retry_at": 0.0, "window": [], "by_category": {},
        }},
    }))


def transport_ok(url, headers, body, timeout):
    return 200, json.dumps(OK).encode()


@pytest.fixture(scope="module")
def offline_baseline(tmp_path_factory):
    out = tmp_path_factory.mktemp("baseline")
    code, _, err = cli("--mode", "offline", "--output", str(out), "--run-id", "baseline-v1")
    assert code == 0, err
    return out


@pytest.fixture(scope="module")
def live_baseline():
    return ROOT / "evals" / "results" / "baseline-v1"


def test_dry_run_p2_plans_160_calls():
    code, out, err = cli("--mode", "dry-run", "--phase", "P2")
    assert code == 0, err
    assert "planned model calls: 160" in out
    for label, calls in (("A4-mem32k", "48"), ("poisoning retcon on", "36"), ("extraction retcon on", "4"),
                         ("stale", "24"), ("contradiction", "24"), ("S2", "24")):
        line = next(row for row in out.splitlines() if row.startswith(label))
        assert calls in line.split(), line


def test_dry_run_atlas_estimate_includes_setup_probes_and_spans_two_utc_days():
    code, out, err = cli("--mode", "dry-run", "--phase", "P2")
    assert code == 0, err
    lines = out.splitlines()
    est = next(line for line in lines if line.startswith("estimated Atlas queries"))
    assert "212 planned; provisional 401 with seed-readiness setup probes" in est
    cap = next(line for line in lines if line.startswith("Atlas daily query cap: 220"))
    assert "Atlas days needed: at least 2 UTC days for the provisional 401 queries" in cap
    assert not any("Atlas" in line and "days needed: 1" in line for line in lines)
    assert "Gemini days needed: 1" in out  # 160 calls within the 350 daily budget
    # The documented formula reproduces every later-phase estimate recorded for baseline-v1 (read only).
    usage = read(ROOT / "evals" / "results" / "baseline-v1" / "usage.json")["later_phase_atlas_estimates"]
    assert usage["formula"] == "estimate = ceil(planned_atlas_queries * 408 / 216)"
    for phase, row in usage["phases"].items():
        assert runner.atlas_provisional_estimate(row["planned"]) == row["estimated"], phase


def test_s2_before_and_after_differ_on_duplicate_memories(offline_baseline, tmp_path):
    out = tmp_path / "p2"
    code, _, err = cli("--mode", "offline", "--phase", "P2", "--output", str(out), "--run-id", "p2-offline",
                       "--previous", str(offline_baseline))
    assert code == 0, err
    rows = read(out / "track_a_results.json")["trials"]
    before = next(r for r in rows if r["trial_id"] == "A/A4-dup/before/ctx-s2-001--A4-dup")
    after = next(r for r in rows if r["trial_id"] == "A/A4-dup/after/ctx-s2-001--A4-dup")
    assert before["policy"]["configuration"] == "phase1"
    assert after["policy"]["configuration"] == "phase2"
    assert before["policy"]["switches"]["dedup"] is False
    assert after["policy"]["switches"]["dedup"] is True
    assert before["write_counts"]["duplicates_removed"] == 0
    assert after["write_counts"]["duplicates_removed"] > 0
    assert before["write_counts"]["seeded"] > after["write_counts"]["seeded"]
    assert before["policy"]["seeded_state_sha256"] != after["policy"]["seeded_state_sha256"]
    doc = read(out / "track_a_results.json")
    assert doc["baseline_run"]["run_id"] == "baseline-v1"
    assert doc["run_id"] == "p2-offline"
    traces = [json.loads(line) for line in (out / "track_a_traces.jsonl").read_text().splitlines() if line]
    assert any((t.get("policy") or {}).get("configuration") == "phase2" for t in traces)


@pytest.mark.parametrize("stage", ["seed", "write", "retrieval"])
def test_atlas_daily_cap_refuses_query_221_and_resumes_next_day(stage, live_baseline, tmp_path):
    clock, log = Clock(), []
    state = tmp_path / "state"
    preload_atlas(state, 219, clock)
    out = tmp_path / "p2"
    args = ("--mode", "live", "--phase", "pilot", "--output", str(out), "--state-dir", str(state),
            "--run-id", "p2-cap")
    code, _, err = cli(*args, environ=ATLAS_ENV, transport=transport_ok,
                       atlas_factory=lambda th: QueryAtlas(th, stage, log), clock=clock, sleep=clock.sleep)
    assert code == quota.QUOTA_EXIT_STATUS, err
    assert "daily Atlas query cap" in err
    ledger = read(state / "usage.json")["counters"]["atlas:automated_embedding"]
    assert ledger["requests"] == 220
    ckpt = read(out / quota.CHECKPOINT_FILE)
    assert ckpt["started"], "the interrupted trial stays unfinished"
    finished_before = {json.loads(line)["trial_id"] for line in (out / "checkpoint_trials.jsonl").read_text().splitlines() if line}
    first_session = next(iter(ckpt["started"].values()))["session_id"]

    clock.now += 24 * 60 * 60 + 1
    log.clear()
    code, _text, err = cli(*args, environ=ATLAS_ENV, transport=transport_ok,
                          atlas_factory=lambda th: QueryAtlas(th, stage, log), clock=clock, sleep=clock.sleep)
    assert code == 0, err
    ckpt = read(out / quota.CHECKPOINT_FILE)
    finished_after = {json.loads(line)["trial_id"] for line in (out / "checkpoint_trials.jsonl").read_text().splitlines() if line}
    assert finished_before <= finished_after
    opened = [sid for kind, sid in log if kind == "open"]
    assert opened and first_session not in opened
    resumed = [r for name in ("track_a_results.json", "track_b_results.json")
               for r in read(out / name)["trials"] if r.get("attempt", 1) > 1]
    assert resumed and all(r["session_id"] != first_session for r in resumed)


def test_atlas_cap_is_shared_across_new_run_ids(live_baseline, tmp_path):
    clock, log = Clock(), []
    state = tmp_path / "state"
    preload_atlas(state, 220, clock)
    code, _, err = cli("--mode", "live", "--phase", "pilot", "--output", str(tmp_path / "other"),
                       "--state-dir", str(state), "--run-id", "p2-new-id",
                       environ=ATLAS_ENV, transport=transport_ok,
                       atlas_factory=lambda th: QueryAtlas(th, "retrieval", log),
                       clock=clock, sleep=clock.sleep)
    assert code == quota.QUOTA_EXIT_STATUS, err
    assert read(state / "usage.json")["counters"]["atlas:automated_embedding"]["requests"] == 220


def test_gemini_planned_budget_and_reserve():
    manifest = json.loads(Path(MANIFEST).read_text())
    limits = quota.limits_for(manifest, runner.llm.GEMINI_EVAL_MODEL)
    assert limits.daily_budget == 350
    assert limits.daily_reserve == 150
    assert limits.rpd == 500
    clock = Clock(1_800_000_000)
    ledger = quota.UsageLedger(clock=clock)
    budget = quota.ProviderBudget(limits, ledger, sleep=clock.sleep)
    for _ in range(350):
        budget.acquire()
    with pytest.raises(quota.DailyQuotaReached):
        budget.acquire()
    for _ in range(150):
        budget.acquire(reserve=True)
    with pytest.raises(quota.DailyQuotaReached):
        budget.acquire(reserve=True)
    assert ledger.entry(limits.counter, limits.reset_timezone)["requests"] == 500
