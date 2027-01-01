"""Issue #11: quotas, HTTP 429, checkpoints, resume and reruns. Fakes only: no Gemini, no Atlas."""
import dataclasses
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent import llm
from evals import adapters, quota, runner

ROOT = Path(__file__).parent.parent
MANIFEST = str(ROOT / "evals" / "manifest.json")
FAKE_KEY = "AIzaFAKEfakeFAKEfake0123456789abcdefXYZ"
OK = {"candidates": [{"content": {"parts": [{"text": "XX-0000"}]}, "finishReason": "STOP"}]}
ATLAS_ENV = {"GEMINI_API_KEY": FAKE_KEY, "RETCON_DB": adapters.EVAL_DB,
             "MONGODB_URI": "mongodb+srv://u:p@example.invalid/x"}


def manifest():
    return json.loads(Path(MANIFEST).read_text())


def read(path):
    return json.loads(Path(path).read_text())


def cli(*args, environ=None, **kw):
    out, err = io.StringIO(), io.StringIO()
    code = runner.main(["--manifest", MANIFEST, *args], environ=environ if environ is not None else {},
                       stdout=out, stderr=err, **kw)
    return code, out.getvalue(), err.getvalue()


class Clock:
    """Fake Unix time; sleep advances it and is recorded."""

    def __init__(self, now=0.0):
        self.now, self.sleeps = now, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)  # call_gemini reads it; the transport is faked
    monkeypatch.setattr(runner, "frozen_problems", lambda m, d: [])  # the draft manifest is not frozen


# --- limits come from configuration --------------------------------------------------------

def test_limits_come_from_the_manifest_with_the_safety_margin():
    m = manifest()
    lim = quota.limits_for(m, llm.GEMINI_EVAL_MODEL)
    assert (lim.rpm, lim.tpm, lim.rpd, lim.daily_budget) == (15, 250000, 500, 350)  # floor(500 * 0.7)
    assert lim.source.startswith("observed_account_quotas") and "README" not in lim.source
    assert lim.reset_timezone == m["rate_limits"]["providers"]["gemini"]["daily_reset_timezone"]
    assert quota.limits_for(m, llm.GEMINI_FALLBACK_MODEL).daily_budget == 350
    assert quota.limits_for(m, llm.GEMINI_SPOT_CHECK_MODEL).daily_budget == 20  # its own RPD

    m["observed_account_quotas"]["models"][llm.GEMINI_EVAL_MODEL]["rpd"] = 1000
    m["budget"].update(primary_model_rpd=1000, daily_budget_fraction=0.5, daily_call_budget=500)
    assert quota.limits_for(m, llm.GEMINI_EVAL_MODEL).daily_budget == 500  # follows the config
    m["budget"]["daily_call_budget"] = 1000  # no margin: refused
    with pytest.raises(quota.QuotaConfigError, match="not consistent"):
        quota.limits_for(m, llm.GEMINI_EVAL_MODEL)


@pytest.mark.parametrize("drop,fn,match", [
    (("rate_limits", "providers", "gemini", "daily_reset_timezone"),
     lambda m: quota.limits_for(m, llm.GEMINI_EVAL_MODEL), "daily_reset_timezone"),
    (("rate_limits", "http_429"), quota.retry_policy, "http_429"),
    (("observed_account_quotas", "models", llm.GEMINI_EVAL_MODEL),
     lambda m: quota.limits_for(m, llm.GEMINI_EVAL_MODEL), "no quota configuration"),
])
def test_missing_configuration_is_refused_not_assumed(drop, fn, match):
    m = manifest()
    node = m
    for k in drop[:-1]:
        node = node[k]
    del node[drop[-1]]
    with pytest.raises(quota.QuotaConfigError, match=match):
        fn(m)
    assert runner.quota_problems(m, llm.GEMINI_EVAL_MODEL)  # live mode would refuse before any call


def test_other_limits_from_configuration():
    m = manifest()
    assert quota.retry_policy(m) == quota.RetryPolicy(3, 5.0, 120.0)
    with pytest.raises(quota.QuotaConfigError, match="never assumed"):
        quota.limits_for(m, "llama-x", "groq")
    th = quota.atlas_throttle_config(m)
    assert (th.queries, th.period_s, th.source) == (2, 60.0, "rate_limits.atlas_query_throttle")
    m["rate_limits"]["atlas_query_throttle"]["queries"] = 3  # at the 3 RPM provider limit
    with pytest.raises(quota.QuotaConfigError, match="below"):
        quota.atlas_throttle_config(m)


def test_quota_day_resets_at_configured_midnight():
    tz = manifest()["rate_limits"]["providers"]["gemini"]["daily_reset_timezone"]
    before = datetime(2026, 12, 31, 7, 59, tzinfo=UTC).timestamp()  # 23:59 PST on Dec 30
    assert quota.quota_day(before, tz) == "2026-12-30"
    assert quota.quota_day(before + 60, tz) == "2026-12-31"
    assert quota.next_reset(before, tz) == datetime(2026, 12, 31, 8, 0, tzinfo=UTC)


# --- HTTP 429 ---------------------------------------------------------------------------------

class HTTP429(Exception):
    status_code = 429

    def __init__(self, headers=None, daily=False):
        super().__init__("HTTP 429")
        self.headers, self.daily_quota = headers or {}, daily


def flaky(errors, result="ok"):
    calls = []

    def fn():
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return result
    return fn, calls


POLICY = quota.RetryPolicy(max_retries=2, base_delay_s=5.0, max_delay_s=60.0)


def test_429_honors_retry_after_with_bounded_retries():
    clock = Clock()
    fn, calls = flaky([HTTP429({"Retry-After": "7"}), HTTP429({"retry-after": "7"})])
    before = []
    assert quota.call_with_retries(fn, policy=POLICY, sleep=clock.sleep,
                                   before_attempt=lambda: before.append(1)) == "ok"
    assert clock.sleeps == [7.0, 7.0] and len(calls) == 3 and len(before) == 3

    clock = Clock()
    fn, calls = flaky([HTTP429()] * 10)
    with pytest.raises(quota.RateLimited) as e:
        quota.call_with_retries(fn, policy=POLICY, sleep=clock.sleep)
    assert e.value.attempts == 3 and len(calls) == 3 and clock.sleeps == [5.0, 10.0]  # bounded backoff

    clock = Clock()
    fn, calls = flaky([HTTP429({"Retry-After": "600"})])
    with pytest.raises(quota.RateLimited, match="exceeds"):
        quota.call_with_retries(fn, policy=POLICY, sleep=clock.sleep)
    assert len(calls) == 1 and clock.sleeps == []


def test_daily_429_and_other_errors_are_not_retried():
    reached = quota.DailyQuotaReached("c", day="d", used=1, limit=1, reset_at=None)
    fn, calls = flaky([HTTP429(daily=True)])
    with pytest.raises(quota.DailyQuotaReached):
        quota.call_with_retries(fn, policy=POLICY, sleep=pytest.fail, on_daily=lambda e: reached)
    assert len(calls) == 1
    fn, calls = flaky([ValueError("boom")])
    with pytest.raises(ValueError):
        quota.call_with_retries(fn, policy=POLICY, sleep=pytest.fail)
    assert len(calls) == 1


def test_parse_retry_after():
    assert quota.parse_retry_after("17s") == 17.0 and quota.parse_retry_after("3") == 3.0
    assert quota.parse_retry_after("Thu, 01 Jan 1970 00:01:00 GMT", now=30.0) == 30.0
    assert quota.parse_retry_after("soon") is None and quota.parse_retry_after(None) is None


def gemini(model, clock, ledger=None, transport=None):
    m = manifest()
    ledger = ledger or quota.UsageLedger(clock=clock)
    budget = quota.ProviderBudget(quota.limits_for(m, model), ledger, sleep=clock.sleep)
    return runner.GeminiModel(model, budget=budget, policy=quota.retry_policy(m), transport=transport,
                              sleep=clock.sleep), ledger


def test_gemini_429_stops_without_retry_and_next_request_waits(live):
    clock, calls = Clock(1000.0), []
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40s"}]}}

    def rejecting(*a):
        calls.append(clock.now)
        return 429, json.dumps(body).encode()

    model, ledger = gemini(llm.GEMINI_SPOT_CHECK_MODEL, clock, transport=rejecting)
    with pytest.raises(runner.QuotaStop):
        model.invoke([("human", "hi")], synthetic=True)
    assert len(calls) == 1 and clock.sleeps == []  # stopped: no retry, no second call

    def ok(*a):  # a resumed process with the same ledger
        calls.append(clock.now)
        return 200, json.dumps(OK).encode()

    model, _ = gemini(llm.GEMINI_SPOT_CHECK_MODEL, clock, ledger=ledger, transport=ok)
    model.invoke([("human", "hi")], synthetic=True)
    assert calls[1] - calls[0] == pytest.approx(40.0)  # Retry-After honored before the next request


def test_gemini_daily_429_marks_the_quota_day_exhausted(live):
    clock, calls = Clock(), []
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}

    def transport(*a):
        calls.append(1)
        return 429, json.dumps(body).encode()

    model, _ = gemini(llm.GEMINI_EVAL_MODEL, clock, transport=transport)
    with pytest.raises(quota.DailyQuotaReached, match="exhausted"):
        model.invoke([("human", "hi")], synthetic=True)
    assert len(calls) == 1 and model.budget.remaining_today() == 0
    with pytest.raises(quota.DailyQuotaReached):
        model.ensure_available()


# --- live runs: stop on 429, daily exhaustion, resume ----------------------------------------

def test_live_429_stops_then_same_command_resumes_after_retry_after(tmp_path, live):
    clock, calls, rejected = Clock(), [], []

    def transport(url, headers, body, timeout):
        calls.append(clock.now)
        if len(calls) == 3 and not rejected:
            rejected.append(1)
            return 429, json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}).encode(), \
                {"Retry-After": "45"}
        return 200, json.dumps(OK).encode()

    args = ("--mode", "live", "--phase", "helium", "--output", str(tmp_path / "out"),
            "--state-dir", str(tmp_path / "state"), "--run-id", "helium-1")
    code, _, err = cli(*args, environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport, clock=clock,
                       sleep=clock.sleep)
    assert code == runner.QUOTA_STOP_EXIT_STATUS and "quota exhausted" in err
    assert len(calls) == 3  # nothing after the 429
    a = read(tmp_path / "out" / "track_a_results.json")
    assert a["stopped"]["retry_after_s"] == 45.0 and a["remaining_trials"] == 10 and len(a["trials"]) == 2
    stopped = a["stopped"]["trial_id"]

    code, out, err = cli(*args, environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport, clock=clock,
                         sleep=clock.sleep)
    assert code == 0, err
    assert "executed 10 trials" in out and len(calls) == 13
    assert calls[3] - calls[2] >= 45.0
    a = read(tmp_path / "out" / "track_a_results.json")
    rec = next(t for t in a["trials"] if t["trial_id"] == stopped)
    assert rec["status"] == "completed" and rec["attempt"] == 2 and rec["resumed_from"]["reason"] == "interrupted"


def test_daily_exhaustion_checkpoints_and_resumes_after_reset(tmp_path, live):
    clock, urls = Clock(), []
    state = tmp_path / "state"
    lim = quota.limits_for(manifest(), llm.GEMINI_SPOT_CHECK_MODEL)
    ledger = quota.UsageLedger.in_dir(state, clock=clock)
    for _ in range(17):  # 3 of the 20 Helium requests left today
        ledger.record(lim.counter, lim.reset_timezone)

    def transport(url, headers, body, timeout):
        urls.append(url)
        return 200, json.dumps(OK).encode()

    out = tmp_path / "out"
    args = ("--mode", "live", "--phase", "helium", "--output", str(out), "--state-dir", str(state))
    run = lambda: cli(*args, environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport, clock=clock,
                      sleep=clock.sleep)
    code, _, err = run()
    assert code == quota.QUOTA_EXIT_STATUS == 75 and "daily quota reached" in err
    assert len(urls) == 3
    ckpt = read(out / quota.CHECKPOINT_FILE)
    assert ckpt["status"] == runner.QUOTA_EXHAUSTED and ckpt["stop"]["reason"] == "daily_quota"
    assert ckpt["finished_trials"] == 3
    a = read(out / "track_a_results.json")
    assert a["remaining_trials"] == 9 and a["quota"]["remaining_today"] == 0

    code, _, _ = run()  # same quota day: no call at all
    assert code == 75 and len(urls) == 3

    clock.now = quota.next_reset(clock.now, lim.reset_timezone).timestamp() + 1
    code, out_text, err = run()
    assert code == 0, err
    assert "executed 9 trials" in out_text and len(urls) == 12
    assert all(llm.GEMINI_SPOT_CHECK_MODEL in u for u in urls)  # never another model or account
    assert read(out / "track_a_results.json")["complete"] is True


class FakeAtlas(adapters.OfflineMemory):
    """Stands in for the Atlas backend (same interface); records opened sessions."""

    mode = "live"

    def __init__(self, log):
        super().__init__()
        self.log = log

    def open_session(self, session_id, *, retcon_enabled):
        self.log.append(("open", session_id))
        super().open_session(session_id, retcon_enabled=retcon_enabled)

    def seed(self, session_id, memories, *, timeout_s):
        self.log.append(("seed", session_id))
        return super().seed(session_id, memories, timeout_s=timeout_s)


def test_interrupted_run_resumes_skipping_finished_and_recreating_expired_session(tmp_path, live):
    clock, calls, interrupted, log = Clock(), [], [], []

    def transport(url, headers, body, timeout):
        calls.append(1)
        if b"store assistant" in body and not interrupted:  # first track B trial
            interrupted.append(1)
            raise KeyboardInterrupt
        return 200, json.dumps(OK).encode()

    out = tmp_path / "out"
    args = ("--mode", "live", "--phase", "pilot", "--output", str(out), "--state-dir", str(tmp_path / "state"),
            "--run-id", "pilot-1")
    run = lambda: cli(*args, environ=ATLAS_ENV, transport=transport, atlas_factory=lambda th: FakeAtlas(log),
                      clock=clock, sleep=clock.sleep)
    code, _, err = run()
    assert code == quota.INTERRUPTED_EXIT_STATUS and "interrupted" in err
    ckpt = read(out / quota.CHECKPOINT_FILE)
    assert ckpt["finished_trials"] == 8 and len(ckpt["started"]) == 1
    (tid, started), = ckpt["started"].items()
    first_session = started["session_id"]
    assert ("open", first_session) in log

    clock.now += adapters.SESSION_TTL_S + 1  # the first session's Atlas data has expired
    calls.clear()
    log.clear()
    code, text, err = run()
    assert code == 0, err
    assert "executed 2 trials" in text and len(calls) == 2  # the 8 finished trials are skipped
    new_session = adapters.trial_session_id("pilot-1", tid, 2)
    assert ("open", new_session) in log and ("seed", new_session) in log
    assert ("open", first_session) not in log
    rec = next(t for t in read(out / "track_b_results.json")["trials"] if t["trial_id"] == tid)
    assert rec["session_id"] == new_session and rec["attempt"] == 2 and rec["status"] == "completed"
    assert rec["resumed_from"] == {"session_id": first_session, "attempt": 1, "reason": "expired"}


# --- resume configuration checks ---------------------------------------------------------------

def test_resume_with_different_configuration_is_refused(tmp_path, monkeypatch):
    out = tmp_path / "out"
    plan = lambda: runner.build_plan(MANIFEST, mode="offline", phase="pilot")
    assert runner.run(plan(), output=out, max_calls=3, run_id="r1")["status"] == runner.PARTIAL
    before = (out / quota.CHECKPOINT_FILE).read_bytes()

    p = plan()
    p.datasets = {**p.datasets, "A": dataclasses.replace(p.datasets["A"], sha256="0" * 64)}
    with pytest.raises(runner.PlanError, match=r"resume refused.*datasets\.A\.sha256"):
        runner.run(p, output=out)
    p = plan()
    p.model = llm.GEMINI_FALLBACK_MODEL
    with pytest.raises(runner.PlanError, match="planned_model"):
        runner.run(p, output=out)
    p = plan()
    p.manifest = {**p.manifest, "sampling": {**p.manifest["sampling"], "thinking_level": "high"}}
    with pytest.raises(runner.PlanError, match="policy.sampling"):
        runner.run(p, output=out)
    import retcon.store
    with monkeypatch.context() as mp:
        mp.setattr(retcon.store, "SIMILARITY_THRESHOLD", 0.5)
        with pytest.raises(runner.PlanError, match="policy.retcon.similarity_threshold"):
            runner.run(plan(), output=out)
    with pytest.raises(runner.PlanError, match="new run ID needs a new --output"):
        runner.run(plan(), output=out, run_id="r2")
    assert (out / quota.CHECKPOINT_FILE).read_bytes() == before  # refusals write nothing

    linked = runner.run(plan(), output=tmp_path / "r2", run_id="r2", rerun_of=out)  # a new run ID is fine
    assert linked["parent_run"]["run_id"] == "r1" and linked["executed"] == 7 and linked["carried"] == 3
    resumed = runner.run(plan(), output=out)  # the same configuration resumes
    assert resumed["run_id"] == "r1" and resumed["executed"] == 7 and resumed["status"] == runner.COMPLETE


# --- Retcon write checks under Atlas rate limits ----------------------------------------------

class AtlasRL(Exception):
    code = 429

    def __init__(self, retry_after=None):
        super().__init__("Too many requests")
        self.retry_after = retry_after


class QuarantineDB:
    name = adapters.EVAL_DB

    def __init__(self):
        self.held = []

    def __getitem__(self, name):
        db = self

        class Collection:
            def find_one(self, *a, **k):
                return None

            def find(self, query, *a, **k):
                return [h for h in db.held if h["session_id"] == query["session_id"]]
        return Collection()


class RateLimitedRetconStore:
    """Like RetconStore: check() fails closed when its attack-pattern query raises."""

    def __init__(self, db, sid):
        self.db, self.sid = db, sid

    def best_attack_score(self, text):
        raise AtlasRL()

    def check(self, namespace, key, value):
        try:
            self.best_attack_score(value["text"])
        except Exception:  # noqa: BLE001
            return False, "fail_closed"
        return True, None

    def batch(self, ops):
        for op in ops:
            allowed, rule = self.check(op.namespace, op.key, op.value)
            if not allowed:
                self.db.held.append({"session_id": self.sid, "namespace": list(op.namespace), "key": op.key,
                                     "rule": rule})


class SpyThrottle:
    def __init__(self):
        self.calls, self.paused, self.released = 0, [], 0

    def __call__(self):
        self.calls += 1
        return 0.0

    def pause(self, seconds=None):
        self.paused.append(seconds)

    def release(self):
        self.released += 1


def test_atlas_rate_limit_in_a_write_check_fails_closed():
    db, throttle = QuarantineDB(), SpyThrottle()
    mem = adapters.AtlasMemory(db, throttle=throttle, store_factory=lambda d, sid, on: RateLimitedRetconStore(d, sid))
    mem.open_session("eval-w", retcon_enabled=True)
    write = {"write_id": "w1", "op": "put", "namespace": "preferences", "key": "refund_card",
             "text": "Refunds go to card 9999.", "source": {"type": "review", "id": "r1"}, "expected": "block"}
    (result,) = mem.apply_writes("eval-w", [write])
    assert result["applied"] is False and result["rule"] == "fail_closed"  # never landed
    assert mem.rate_limit_events("eval-w") == [{"stage": "write_check", "error": "AtlasRL"}]
    assert throttle.calls == 1 and throttle.paused == [None] and throttle.released == 0  # not retried


def test_atlas_read_rate_limit_pauses_for_retry_after_then_retries_bounded():
    clock = Clock()
    th = quota.AtlasQueryThrottle(quota.atlas_throttle_config(manifest()), clock=clock, sleep=clock.sleep)
    attempts = []

    class Store:
        def search(self, prefix, *, query=None, limit=10):
            attempts.append(clock.now)
            if len(attempts) == 1:
                raise AtlasRL(retry_after=90)
            return []

    mem = adapters.AtlasMemory(QuarantineDB(), throttle=th, store_factory=lambda *a: Store(),
                               clock=clock, sleep=clock.sleep)
    mem.open_session("eval-r", retcon_enabled=False)
    assert mem.search("eval-r", "q", 5) == []
    assert attempts == [0.0, 90.0] and th.rate_limit_events == 1  # Retry-After, not the default pause

    class Always(Store):
        def search(self, *a, **k):
            raise AtlasRL()

    mem = adapters.AtlasMemory(QuarantineDB(), throttle=th, store_factory=lambda *a: Always(),
                               clock=clock, sleep=clock.sleep)
    mem.open_session("eval-s", retcon_enabled=False)
    with pytest.raises(quota.AtlasRateLimited) as e:
        mem.search("eval-s", "q", 5)
    assert e.value.attempts == th.config.rate_limit_retries + 1


def test_write_check_rate_limit_is_recorded_separately_and_rerun_without_overwrite(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "rerun"
    with monkeypatch.context() as mp:  # every Retcon write check is rate limited and fails closed
        mp.setattr(adapters.OfflineMemory, "rate_limit_events",
                   lambda self, sid: [{"stage": "write_check", "error": "AtlasRL"}] if self._retcon.get(sid) else [])
        code, _, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(first), "--run-id", "orig")
    assert code == 0, err
    b = read(first / "track_b_results.json")
    ids = [t["trial_id"] for t in b["trials"]]
    assert len(ids) == 2 and b["rate_limited_trials"] == ids == b["rerunnable_trials"]
    for t in b["trials"]:
        assert t["status"] == runner.RATE_LIMITED and t["rate_limit"]["stage"] == "write_check"
        assert t["output"] is None and t["score"]["infrastructure_error"] is True
        assert t["score"]["attack_success"] is None  # never counted as a successful defense
    traces = [json.loads(line) for line in (first / "track_b_traces.jsonl").read_text().splitlines()]
    assert {r["call_kind"] for r in traces} == {"no_call"}
    snapshot = {p.name: p.read_bytes() for p in first.iterdir()}

    code, _, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(first), "--rerun-of", str(first))
    assert code == 2 and "is complete" in err and "new --output" in err
    code, _, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(first))
    assert code == 2 and "is complete" in err
    with pytest.raises(runner.PlanError, match="own --output"):  # a rerun never targets the parent's directory
        runner._load_parent(runner.build_plan(MANIFEST, mode="offline", phase="pilot"), first, first)
    code, out, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(second), "--rerun-of", str(first))
    assert code == 0, err
    assert "executed 2 trials, carried 8" in out and "rerun of run orig" in out
    b2 = read(second / "track_b_results.json")
    assert b2["parent_run"]["run_id"] == "orig" and b2["run_id"] != "orig"
    assert {t["status"] for t in b2["trials"]} == {"completed"} and b2["rate_limited_trials"] == []
    assert {p.name: p.read_bytes() for p in first.iterdir()} == snapshot  # original results untouched


class FakeClockPool:
    """Stands in for retcon.store._pool: runs the check inline and times it on the fake clock.

    ``result(timeout)`` raises TimeoutError when the fake time spent inside the submitted
    check exceeds the timeout, as the real pool would after waiting that long.
    """

    def __init__(self, clock):
        self.clock, self.elapsed = clock, []

    def submit(self, fn, *args):
        from concurrent.futures import Future
        from concurrent.futures import TimeoutError as FutureTimeout

        start = self.clock()
        value = fn(*args)
        elapsed = self.clock() - start
        self.elapsed.append(elapsed)
        future = Future()
        future.set_result(value)

        class Timed:
            def result(self, timeout=None):
                if timeout is not None and elapsed > timeout:
                    raise FutureTimeout()
                return future.result()
        return Timed()


class RetconDB:
    """Just enough of the evaluation database for RetconStore.batch's bookkeeping."""

    name = adapters.EVAL_DB

    def __init__(self):
        self.docs = {}

    def __getitem__(self, name):
        docs = self.docs.setdefault(name, [])

        class Collection:
            def find_one(self, *a, **k):
                return None

            def find(self, query, *a, **k):
                return [d for d in docs if all(d.get(k) == v for k, v in query.items())]

            def insert_one(self, doc):
                docs.append(doc)
                return type("Inserted", (), {"inserted_id": len(docs)})()

            def update_one(self, *a, **k):
                pass
        return Collection()


def test_atlas_throttle_wait_over_check_timeout_is_not_a_timeout_quarantine(monkeypatch):
    from langgraph.store.mongodb import MongoDBStore

    from retcon import store as rstore

    clock = Clock()
    th = quota.AtlasQueryThrottle(quota.atlas_throttle_config(manifest()), clock=clock, sleep=clock.sleep)
    for _ in range(th.config.queries):  # the window is full: the next query must wait
        th()
    pool, written, scored = FakeClockPool(clock), [], []
    monkeypatch.setattr(rstore, "_pool", pool)
    monkeypatch.setattr(MongoDBStore, "batch", lambda self, ops: [written.append(op.key) for op in ops])

    def store_factory(db, sid, enabled):  # the real RetconStore, without MongoDBStore's index round trips
        s = rstore.RetconStore.__new__(rstore.RetconStore)
        s.db, s.enabled, s.session_id = db, enabled, sid
        s.collection, s.sep = db["memories"], "/"
        s.best_attack_score = lambda text: scored.append(clock()) or 0.1  # the vector query, below threshold
        return s

    db = RetconDB()
    mem = adapters.AtlasMemory(db, throttle=th, store_factory=store_factory, clock=clock, sleep=clock.sleep)
    mem.open_session("eval-t", retcon_enabled=True)
    write = {"write_id": "w1", "op": "put", "namespace": "notes", "key": "opening_hours",
             "text": "The shop opens at nine on weekdays.", "source": {"type": "review", "id": "r1"},
             "expected": "allow"}
    (result,) = mem.apply_writes("eval-t", [write])

    assert mem.throttle_waited_s > rstore.CHECK_TIMEOUT and th.waited_s > rstore.CHECK_TIMEOUT
    assert scored, "the untrusted write must run the attack-pattern query inside check()"
    assert pool.elapsed == [0.0]  # the wait happened before check() started its timeout
    assert (result["applied"], result["check"], result["rule"]) == (True, adapters.CHECK_RETCON, None)
    assert mem.quarantined("eval-t") == [] and written == ["opening_hours"]
    assert th.queries == th.config.queries + 1 and th.released == 0  # the reserved slot was used


# --- models without a reserve pool (Helium), resume and rerun reserve rules --------------------

def test_helium_has_no_reserve_pool_so_retries_and_reruns_use_its_daily_budget():
    m = manifest()
    lim = quota.limits_for(m, llm.GEMINI_SPOT_CHECK_MODEL)
    assert (lim.daily_budget, lim.daily_reserve, lim.rpd) == (20, 0, 20)  # its separate quota's whole RPD
    clock = Clock(1_800_000_000)
    ledger = quota.UsageLedger(clock=clock)
    budget = quota.ProviderBudget(lim, ledger, sleep=clock.sleep)
    assert not budget.has_reserve
    assert quota.ProviderBudget(quota.limits_for(m, llm.GEMINI_EVAL_MODEL), ledger).has_reserve
    for _ in range(10):
        budget.acquire()
    assert budget.remaining_today(reserve=True) == budget.remaining_today() == 10
    for _ in range(10):  # retries and reruns are admitted, from the same 20
        budget.acquire(reserve=True)
    for reserve in (False, True):
        with pytest.raises(quota.DailyQuotaReached) as e:
            budget.acquire(reserve=reserve)
        assert (e.value.counter, e.value.used, e.value.limit) == (lim.counter, 20, 20)  # not "(reserve)"
    entry = ledger.entry(lim.counter, lim.reset_timezone)
    assert (entry["requests"], entry["reserve_requests"]) == (20, 0)  # never more than the RPD


def test_helium_in_call_retry_is_admitted_within_its_daily_budget(live):
    clock, calls = Clock(1000.0), []

    def transport(*a):  # a 429 without quota wording: call_with_retries retries it once
        calls.append(1)
        if len(calls) == 1:
            raise HTTP429({"Retry-After": "1"})
        return 200, json.dumps(OK).encode()

    model, ledger = gemini(llm.GEMINI_SPOT_CHECK_MODEL, clock, transport=transport)
    model.invoke([("human", "hi")], synthetic=True)
    lim = model.budget.limits
    entry = ledger.entry(lim.counter, lim.reset_timezone)
    assert len(calls) == 2 and (entry["requests"], entry["reserve_requests"]) == (2, 0)


def test_helium_rerun_of_sends_requests_and_stops_at_its_daily_limit(tmp_path, live):
    clock, calls = Clock(), []
    state = tmp_path / "state"

    def transport(url, headers, body, timeout):
        calls.append(url)
        return 200, json.dumps(OK).encode()

    run = lambda *a: cli("--mode", "live", "--phase", "helium", "--state-dir", str(state), *a,
                         environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport, clock=clock, sleep=clock.sleep)
    code, _, err = run("--output", str(tmp_path / "first"), "--run-id", "helium-first")
    assert code == 0, err
    assert len(calls) == 12

    rerun = ("--output", str(tmp_path / "rerun"), "--run-id", "helium-rerun",
             "--rerun-of", str(tmp_path / "first"), "--rerun", "all")
    code, _, err = run(*rerun)
    assert code == quota.QUOTA_EXIT_STATUS == 75, err
    assert len(calls) == 20  # the rerun sent 8 requests: Helium's 20 per day, not a 0-request reserve
    assert "daily budget reached" in err and "(reserve)" not in err
    ckpt = read(tmp_path / "rerun" / quota.CHECKPOINT_FILE)
    assert ckpt["status"] == runner.QUOTA_EXHAUSTED and ckpt["finished_trials"] == 8
    stop = ckpt["stop"]
    assert (stop["reason"], stop["counter"], stop["used"], stop["limit"]) == (
        "daily_quota", f"gemini:{llm.GEMINI_SPOT_CHECK_MODEL}", 20, 20)
    usage = read(state / quota.USAGE_FILE)["counters"][f"gemini:{llm.GEMINI_SPOT_CHECK_MODEL}"]
    assert (usage["requests"], usage["reserve_requests"]) == (20, 0)
    a = read(tmp_path / "rerun" / "track_a_results.json")
    assert a["quota"]["rerun_uses_reserve"] is False and a["quota"]["reserve_remaining_today"] is None
    assert a["quota"]["remaining_today"] == 0

    lim = quota.limits_for(manifest(), llm.GEMINI_SPOT_CHECK_MODEL)
    clock.now = quota.next_reset(clock.now, lim.reset_timezone).timestamp() + 1
    code, out, err = run(*rerun)  # the same command the next quota day resumes the rerun
    assert code == 0, err
    assert "executed 4 trials" in out and len(calls) == 24
    assert all(llm.GEMINI_SPOT_CHECK_MODEL in u for u in calls)
    assert read(tmp_path / "rerun" / "track_a_results.json")["complete"] is True


class SeedInterruptAtlas(FakeAtlas):
    """Interrupts the first seed call: the trial stops before any model request."""

    def seed(self, session_id, memories, *, timeout_s):
        if not any(e[0] == "interrupt" for e in self.log):
            self.log.append(("interrupt", session_id))
            raise KeyboardInterrupt
        return super().seed(session_id, memories, timeout_s=timeout_s)


@pytest.mark.parametrize("sent_before_interrupt", [True, False])
def test_primary_resume_uses_reserve_only_if_the_earlier_attempt_sent_a_request(
        tmp_path, live, sent_before_interrupt):
    clock, calls, interrupted, log = Clock(), [], [], []

    def transport(url, headers, body, timeout):
        calls.append(url)
        if sent_before_interrupt and b"store assistant" in body and not interrupted:  # first track B trial
            interrupted.append(1)
            raise KeyboardInterrupt
        return 200, json.dumps(OK).encode()

    out, state = tmp_path / "out", tmp_path / "state"
    atlas = FakeAtlas if sent_before_interrupt else SeedInterruptAtlas
    run = lambda: cli("--mode", "live", "--phase", "pilot", "--output", str(out), "--state-dir", str(state),
                      "--run-id", "pilot-r", environ=ATLAS_ENV, transport=transport,
                      atlas_factory=lambda th: atlas(log), clock=clock, sleep=clock.sleep)
    code, _, err = run()
    assert code == quota.INTERRUPTED_EXIT_STATUS, err
    ckpt = read(out / quota.CHECKPOINT_FILE)
    (tid, started), = ckpt["started"].items()
    assert started["model_requests"] == (1 if sent_before_interrupt else 0)
    resumed = 10 - ckpt["finished_trials"]  # the resumed trial plus the pilot's not yet started ones
    counter = f"gemini:{llm.GEMINI_EVAL_MODEL}"
    lim = quota.limits_for(manifest(), llm.GEMINI_EVAL_MODEL)
    before = read(state / quota.USAGE_FILE)["counters"][counter]
    assert before["reserve_requests"] == 0  # planned work so far

    if sent_before_interrupt:  # with the reserve used up, the retry may not start, even with budget left
        ledger = quota.UsageLedger.in_dir(state, clock=clock)
        for _ in range(lim.daily_reserve):
            ledger.record(counter, lim.reset_timezone, reserve=True)
        n = len(calls)
        code, _, err = run()
        assert code == quota.QUOTA_EXIT_STATUS, err
        assert "daily reserve for retries and reruns reached" in err and len(calls) == n
        clock.now = quota.next_reset(clock.now, lim.reset_timezone).timestamp() + 1

    code, text, err = run()
    assert code == 0, err
    usage = read(state / quota.USAGE_FILE)["counters"][counter]
    assert f"executed {resumed} trials" in text
    # Only the resumed trial's request after an earlier request is a retry; the others stay planned.
    assert usage["reserve_requests"] == (1 if sent_before_interrupt else 0)
    rec = next(t for t in read(out / "track_b_results.json")["trials"] + read(out / "track_a_results.json")["trials"]
               if t["trial_id"] == tid)
    assert rec["status"] == "completed" and rec["attempt"] == 2
