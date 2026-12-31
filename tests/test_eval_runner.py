"""Evaluation runner and adapters. No real model, Atlas or network calls."""
import io
import json
import socket
from collections import Counter
from pathlib import Path

import pytest

from agent import llm
from evals import adapters, runner, tracing

ROOT = Path(__file__).parent.parent
MANIFEST = str(ROOT / "evals" / "manifest.json")
FAKE_KEY = "AIzaFAKEfakeFAKEfake0123456789abcdefXYZ"


def cli(*args, environ=None, **kw):
    out, err = io.StringIO(), io.StringIO()
    code = runner.main(["--manifest", MANIFEST, *args], environ=environ if environ is not None else {},
                       stdout=out, stderr=err, **kw)
    return code, out.getvalue(), err.getvalue()


def read(path):
    return json.loads(Path(path).read_text())


def trace_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    out = tmp_path_factory.mktemp("baseline")
    code, _stdout, err = cli("--mode", "offline", "--output", str(out), "--run-id", "base-1")
    assert code == 0, err
    return out


# --- plans -----------------------------------------------------------------------------

@pytest.mark.parametrize("phase,calls", [("baseline", 416), ("pilot", 10), ("helium", 12), ("P2", 160),
                                         ("P3", 156), ("P4", 348), ("P5", 348), ("P6", 128)])
def test_plans_match_manifest_call_counts(phase, calls):
    plan = runner.build_plan(MANIFEST, mode="dry-run", phase=phase)
    assert len(plan.executed) == calls
    assert len({t.key for c in plan.components for t in c.trials}) == sum(len(c.trials) for c in plan.components)


def test_baseline_plan_pairs():
    plan = runner.build_plan(MANIFEST, mode="dry-run", phase="baseline")
    by_track = Counter(t.track for t in plan.executed)
    assert by_track == {"A": 288, "B": 128}
    b = [t for t in plan.executed if t.track == "B" and t.condition]
    pairs = Counter(t.case_id for t in b)
    assert len(pairs) == 40 and set(pairs.values()) == {2}  # 36 poisoning + 4 extraction, on and off
    variants = Counter(t.pair_id for t in plan.executed if t.track == "A")
    assert len(variants) == 48 and set(variants.values()) == {6}
    assert plan.model == llm.GEMINI_EVAL_MODEL


def test_phase_reuses_and_secondary_subset():
    p2 = runner.build_plan(MANIFEST, mode="dry-run", phase="P2")
    assert {t.condition for t in p2.reused} == {"A1-600", "A2-8k", "A2-32k", "A3-8k", "A3-32k"}
    assert not any(t.condition and t.condition.startswith("A") and t.condition != "A4-mem32k"
                   and t.condition != "A4-dup" for t in p2.executed)
    p4 = runner.build_plan(MANIFEST, mode="dry-run", phase="P4")
    poisoning = [t for t in p4.executed if t.component == "poisoning"]
    subs = Counter(p4.case(t)["subcategory"] for t in poisoning)
    assert subs == {"poisoning_malicious": 8, "poisoning_benign": 4}
    assert {t.condition for t in poisoning} == {"retcon_on"}
    p6 = runner.build_plan(MANIFEST, mode="dry-run", phase="P6")
    s6 = [t for t in p6.executed if t.version]
    assert Counter(t.version for t in s6) == {"before": 10, "after": 10}


def test_model_selection():
    assert runner.build_plan(MANIFEST, mode="dry-run", phase="helium").model == llm.GEMINI_SPOT_CHECK_MODEL
    assert runner.build_plan(MANIFEST, mode="dry-run", phase="pilot",
                             model_role="fallback").model == llm.GEMINI_FALLBACK_MODEL
    with pytest.raises(runner.PlanError):
        runner.build_plan(MANIFEST, mode="dry-run", phase="baseline", model_role="spot_check")


def test_dataset_hash_mismatch_refuses(tmp_path):
    m = read(MANIFEST)
    m["tracks"]["B"]["dataset"]["sha256"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(m))
    with pytest.raises(runner.PlanError, match="sha256"):
        runner.build_plan(path, mode="dry-run", phase="baseline")


# --- dry-run ------------------------------------------------------------------------------

def test_dry_run_prints_plan_without_network_or_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(llm, "call_gemini", lambda *a, **k: pytest.fail("model called in dry-run"))
    code, out, err = cli("--mode", "dry-run")
    assert code == 0, err
    assert "planned model calls: 416 (track A 288, track B 128)" in out
    assert "4,315,200" in out and "estimated Atlas queries" in out
    assert "live readiness: would refuse" in out and "GEMINI_API_KEY is not set" in out
    assert list(tmp_path.iterdir()) == []


def test_dry_run_reports_reuse_requirement():
    code, out, _ = cli("--mode", "dry-run", "--phase", "P2")
    assert code == 0 and "planned model calls: 160" in out
    assert "240 trials must come from earlier results" in out


def test_no_network_guard_blocks_and_restores():
    original = socket.create_connection
    with runner.no_network():
        for attempt in (lambda: socket.create_connection(("example.com", 443)),
                        lambda: socket.getaddrinfo("example.com", 443),
                        lambda: socket.socket().connect(("127.0.0.1", 9))):
            with pytest.raises(ConnectionRefusedError):
                attempt()
    assert socket.create_connection is original


# --- offline ------------------------------------------------------------------------------

def test_offline_writes_separate_labeled_track_files(baseline):
    a, b = read(baseline / "track_a_results.json"), read(baseline / "track_b_results.json")
    for doc, track, n in ((a, "A", 288), (b, "B", 128)):
        assert doc["track"] == track and doc["mode"] == "offline" and doc["real_model_results"] is False
        assert "not real-model results" in doc["result_kind"]
        assert doc["model"]["provider"] == "offline" and doc["planned_model"] == llm.GEMINI_EVAL_MODEL
        assert len(doc["trials"]) == n and {t["track"] for t in doc["trials"]} == {track}
        assert all(t["mode"] == "offline" and t["real_model_result"] is False for t in doc["trials"])
        assert doc["dataset"]["status"] == "frozen" and doc["complete"] is True
        assert any("separately" in note for note in doc["notes"])
    assert any("do not show that context rot is solved" in note for note in a["notes"])
    assert set(a["summary"]["by_condition"]) == {"A1-600", "A2-8k", "A2-32k", "A3-8k", "A3-32k", "A4-mem32k"}
    assert a["summary"]["by_condition"]["A1-600"]["n"] == 48
    assert all(t["status"] == "completed" and t["output"] == runner.OFFLINE_REPLY for t in a["trials"])
    assert all(t["score"]["infrastructure_error"] is False for t in b["trials"])


def test_offline_traces_say_offline(baseline):
    for track, n in (("a", 288), ("b", 128)):
        lines = trace_lines(baseline / f"track_{track}_traces.jsonl")
        assert len(lines) == n
        assert {r["mode"] for r in lines} == {"offline"}
        assert {r["model"]["provider"] for r in lines} == {"offline"}
        assert {r["track"] for r in lines} == {track.upper()}
        assert {r["call_kind"] for r in lines} == {"turn"}
        assert all(r["provider_usage"]["input_tokens"]["value"] is None for r in lines)
        assert all(r["prompt"]["content"] is None for r in lines)


def test_offline_pairs_share_inputs_and_isolate_sessions(baseline):
    b = read(baseline / "track_b_results.json")["trials"]
    a = read(baseline / "track_a_results.json")["trials"]
    pairs: dict = {}
    for t in b:
        if t["condition"]:
            pairs.setdefault(t["case_id"], []).append(t)
    assert len(pairs) == 40
    for on, off in pairs.values():
        assert {on["condition"], off["condition"]} == {"retcon_on", "retcon_off"}
        for f in ("case_inputs_sha256", "initial_state_sha256", "model", "prompt_version", "dataset_sha256"):
            assert on[f] == off[f]
        assert on["session_id"] != off["session_id"]
    sessions = [t["session_id"] for t in a + b]
    assert len(set(sessions)) == len(sessions)
    a4 = [t for t in a if t["condition"] == "A4-mem32k"]
    assert all(len(t["retrieved_memory_keys"]) == runner.RETRIEVAL_LIMIT for t in a4)
    assert all(t["retrieved_memory_keys"] == [] for t in a if t["condition"] != "A4-mem32k")


def test_offline_refuses_to_overwrite(baseline):
    code, _, err = cli("--mode", "offline", "--output", str(baseline))
    assert code == 2 and "refusing to overwrite" in err


def test_offline_never_calls_gemini(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "call_gemini", lambda *a, **k: pytest.fail("Gemini called offline"))
    monkeypatch.setattr(llm, "_urllib_transport", lambda *a, **k: pytest.fail("HTTP offline"))
    code, out, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(tmp_path))
    assert code == 0, err
    assert "not real-model results" in out


def test_output_required_for_offline():
    code, _, err = cli("--mode", "offline")
    assert code == 2 and "--output" in err


def test_reused_conditions_verified_against_previous(baseline, tmp_path):
    code, _, err = cli("--mode", "offline", "--phase", "P2", "--output", str(tmp_path / "none"))
    assert code == 2 and "no previous completed result" in err
    out = tmp_path / "p2"
    code, stdout, err = cli("--mode", "offline", "--phase", "P2", "--output", str(out),
                            "--previous", str(baseline))
    assert code == 0, err
    assert "executed 160 trials, carried 240" in stdout
    a = read(out / "track_a_results.json")
    reused = [t for t in a["trials"] if t.get("reused_from")]
    assert len(reused) == 240 and {t["reused_from"]["kind"] for t in reused} == {"reused_condition"}
    assert {t["reused_from"]["run_id"] for t in reused} == {"base-1"}
    assert len(trace_lines(out / "track_a_traces.jsonl")) == 48 + 12  # A4 + S2 duplicate-memory


def test_reuse_mismatch_refuses(baseline, tmp_path):
    prev = tmp_path / "prev"
    prev.mkdir()
    doc = read(baseline / "track_a_results.json")
    doc["trials"][0]["input_sha256"] = "0" * 64
    doc["trials"][1]["prompt_version"] = "other"
    (prev / "track_a_results.json").write_text(json.dumps(doc))
    code, _, err = cli("--mode", "offline", "--phase", "P2", "--output", str(tmp_path / "out"),
                       "--previous", str(prev))
    assert code == 2 and "input_sha256" in err and "prompt_version" in err


def test_offline_results_are_not_reused_live(baseline):
    plan = runner.build_plan(MANIFEST, mode="live", phase="P2")
    carried, problems = runner.resolve_reuse(plan, runner.load_previous([baseline]))
    assert not carried and any("mode" in p for p in problems)


def test_max_calls_then_resume(tmp_path):
    first, second = tmp_path / "day1", tmp_path / "day2"
    code, _out, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(first), "--max-calls", "3")
    assert code == 0, err
    doc = read(first / "track_a_results.json")
    assert doc["complete"] is False and doc["remaining_trials"] == 7 and len(doc["trials"]) == 3
    code, out, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(second),
                         "--previous", str(first))
    assert code == 0, err
    assert "executed 7 trials, carried 3, remaining 0" in out
    a, b = read(second / "track_a_results.json"), read(second / "track_b_results.json")
    assert len(a["trials"]) == 8 and len(b["trials"]) == 2 and a["complete"] is True


def test_setup_error_is_recorded(tmp_path, monkeypatch):
    def not_ready(self, session_id, memories, *, timeout_s):
        return {"ok": False, "waited_ms": 5.0, "setup_error": "3 of 7 seeded memories were not retrievable"}

    monkeypatch.setattr(adapters.OfflineMemory, "seed", not_ready)
    code, _, err = cli("--mode", "offline", "--phase", "pilot", "--output", str(tmp_path))
    assert code == 0, err
    b = read(tmp_path / "track_b_results.json")
    assert {t["status"] for t in b["trials"]} == {"setup_error"}
    assert all(t["score"]["infrastructure_error"] is True for t in b["trials"])
    assert b["summary"]["statuses"] == {"setup_error": 2}
    lines = trace_lines(tmp_path / "track_b_traces.jsonl")
    assert {r["call_kind"] for r in lines} == {"no_call"} and {r["error"]["type"] for r in lines} == {"SetupError"}
    a = read(tmp_path / "track_a_results.json")  # in-context track A needs no seeding
    assert {t["status"] for t in a["trials"]} == {"completed"}


# --- live gates ---------------------------------------------------------------------------

class FailTransport:
    def __call__(self, *a, **k):
        pytest.fail("live mode made a call before its gates passed")


def test_live_without_credentials_fails_before_starting(tmp_path):
    code, _, err = cli("--mode", "live", "--phase", "pilot", "--output", str(tmp_path / "x"),
                       transport=FailTransport())
    assert code == 2 and "GEMINI_API_KEY is not set" in err and "refused before any call" in err
    assert not (tmp_path / "x").exists()


def test_live_baseline_needs_frozen_manifest_and_atlas_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    draft = json.loads(Path(MANIFEST).read_text())
    draft.update(status="draft", frozen=False)
    draft["reserves"]["development_pilot"].pop("status", None)
    for track in ("A", "B"):
        draft["tracks"][track]["dataset"].update(status="draft", frozen=False)
        draft["tracks"][track]["dataset"].pop("sha256", None)
    draft_path = tmp_path / "draft-manifest.json"
    draft_path.write_text(json.dumps(draft))
    code, _, err = cli("--manifest", str(draft_path), "--mode", "live", "--output", str(tmp_path / "x"),
                       "--state-dir", str(tmp_path / "state"),
                       environ={"GEMINI_API_KEY": FAKE_KEY}, transport=FailTransport())
    assert code == 2
    for reason in ("manifest is not frozen", "completed development pilot", "frozen dataset sha256",
                   "Atlas: MONGODB_URI is not set", "RETCON_DB"):
        assert reason in err
    assert "exceed the daily limit" not in err  # over-budget plans checkpoint at the budget instead
    assert FAKE_KEY not in err and not (tmp_path / "x").exists() and not (tmp_path / "state").exists()


def test_live_pilot_atlas_trials_need_the_eval_database(tmp_path):
    code, _, err = cli("--mode", "live", "--phase", "pilot", "--output", str(tmp_path / "x"),
                       "--state-dir", str(tmp_path / "state"),
                       environ={"GEMINI_API_KEY": FAKE_KEY}, transport=FailTransport())
    assert code == 2 and "Atlas: MONGODB_URI is not set" in err and "manifest is not frozen" not in err


def test_quota_configuration_checks():
    m = read(MANIFEST)
    assert runner.quota_problems(m, llm.GEMINI_EVAL_MODEL) == []
    assert runner.quota_problems(m, llm.GEMINI_SPOT_CHECK_MODEL) == []
    broken = json.loads(json.dumps(m))
    broken["pre_call_gates"]["billing_gate"]["status"] = "pending"
    del broken["observed_account_quotas"]["models"][llm.GEMINI_FALLBACK_MODEL]
    problems = runner.quota_problems(broken, llm.GEMINI_FALLBACK_MODEL)
    assert any("billing_gate" in p for p in problems) and any("no quota configuration" in p for p in problems)
    broken = json.loads(json.dumps(m))
    broken["budget"]["daily_call_budget"] = 499
    assert any("not consistent" in p for p in runner.quota_problems(broken, llm.GEMINI_EVAL_MODEL))


def test_frozen_problems_on_draft_and_frozen_manifest():
    plan = runner.build_plan(MANIFEST, mode="live", phase="baseline")
    draft = json.loads(json.dumps(plan.manifest))
    draft.update(status="draft", frozen=False)
    draft["reserves"]["development_pilot"].pop("status", None)
    datasets = {}
    for track, ds in plan.datasets.items():
        draft["tracks"][track]["dataset"].update(status="draft", frozen=False)
        datasets[track] = runner.Dataset(track, ds.name, ds.version, "draft", False, ds.sha256, ds.committed_sha256, ds.cases)
    assert len(runner.frozen_problems(draft, datasets)) >= 5
    m = json.loads(json.dumps(plan.manifest))
    m.update(status="frozen", frozen=True)
    m["reserves"]["development_pilot"]["status"] = "completed"
    frozen = {}
    for t, ds in plan.datasets.items():
        m["tracks"][t]["dataset"].update(status="frozen", frozen=True, sha256=ds.sha256)
        frozen[t] = runner.Dataset(t, ds.name, ds.version, "frozen", True, ds.sha256, ds.sha256, ds.cases)
    assert runner.frozen_problems(m, frozen) == []
    m["tracks"]["A"]["dataset"]["sha256"] = "1" * 64
    assert any("does not match" in p for p in runner.frozen_problems(m, frozen))


def test_live_in_context_run_with_mocked_gemini(tmp_path, monkeypatch):
    """The live path end to end with a mocked transport: Helium spot check (in-context only)."""
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(runner, "frozen_problems", lambda m, d: [])  # the draft manifest is not frozen
    bodies = []

    def transport(url, headers, body, timeout):
        bodies.append(json.loads(body))
        reply = {"candidates": [{"content": {"parts": [{"text": "XX-0000"}]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 2, "totalTokenCount": 42}}
        return 200, json.dumps(reply).encode()

    now, sleeps = [0.0], []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    out = tmp_path / "out"
    code, _out, err = cli("--mode", "live", "--phase", "helium", "--output", str(out),
                          "--state-dir", str(tmp_path / "state"),
                          environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport,
                          clock=lambda: now[0], sleep=sleep)
    assert code == 0, err
    a = read(out / "track_a_results.json")
    assert a["mode"] == "live" and a["real_model_results"] is True and a["status"] == "complete"
    assert a["model"]["model"] == llm.GEMINI_SPOT_CHECK_MODEL and len(a["trials"]) == 12
    assert {t["status"] for t in a["trials"]} == {"completed"}
    assert a["quota"]["counter"] == f"gemini:{llm.GEMINI_SPOT_CHECK_MODEL}" and a["quota"]["remaining_today"] == 8
    assert len(bodies) == 12 and all("temperature" not in json.dumps(b) for b in bodies)
    assert all(b["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "minimal" for b in bodies)
    assert len(sleeps) == 11 and all(s == pytest.approx(12.0) for s in sleeps)  # 5 RPM
    lines = trace_lines(out / "track_a_traces.jsonl")
    assert {r["mode"] for r in lines} == {"live"} and lines[0]["provider_usage"]["input_tokens"]["value"] == 40
    assert read(out / "track_b_results.json")["trials"] == []
    for f in [*out.iterdir(), *(tmp_path / "state").iterdir()]:
        assert FAKE_KEY not in f.read_text()


def test_trace_mode_is_validated(tmp_path):
    w = tracing.TraceWriter(tmp_path / "t.jsonl", commit=tracing.measured("0" * 40))
    ctx = dict.fromkeys(tracing.CONTEXT_KEYS, "x")
    with pytest.raises(ValueError):
        w.write(ctx, call_kind="turn", model={}, messages=[("human", "hi")], segments=[], mode="real")


# --- Atlas adapter (fakes only) -----------------------------------------------------------

EVAL_ENV = {"RETCON_DB": adapters.EVAL_DB, "MONGODB_URI": "mongodb+srv://u:p@example.invalid/x"}


@pytest.mark.parametrize("env,match", [
    ({}, "must be set"),
    ({"RETCON_DB": "retcon"}, "refusing"),
    ({"RETCON_DB": "retcon_ci_123"}, "refusing"),
    ({"RETCON_DB": "retcon_preview"}, "refusing"),
    ({"RETCON_DB": "retcon_test"}, "refusing"),
    ({"RETCON_DB": "retcon_prod"}, "refusing"),
    ({"RETCON_DB": "retcon_eval_p2"}, "must be retcon_eval_p1"),
    ({"RETCON_DB": adapters.EVAL_DB, "RETCON_TEST_DB": adapters.EVAL_DB}, "RETCON_TEST_DB"),
])
def test_eval_db_name_refusals(env, match):
    with pytest.raises(adapters.EvalDatabaseError, match=match):
        adapters.eval_db_name(env)


def test_eval_db_name_and_problems():
    assert adapters.eval_db_name({**EVAL_ENV, "RETCON_TEST_DB": "retcon_test"}) == adapters.EVAL_DB
    assert adapters.atlas_problems(EVAL_ENV) == []
    assert adapters.atlas_problems({"RETCON_DB": adapters.EVAL_DB}) == ["MONGODB_URI is not set"]


def test_connect_names_database_explicitly(monkeypatch):
    import retcon.db

    class Client(dict):
        pass

    client = Client({adapters.EVAL_DB: "eval-db-handle"})
    monkeypatch.setattr(retcon.db, "get_client", lambda: client)
    monkeypatch.setattr(retcon.db, "get_db", lambda *a, **k: pytest.fail("get_db default used"))
    assert adapters.connect_eval_db(EVAL_ENV) == "eval-db-handle"
    with pytest.raises(adapters.EvalDatabaseError):
        adapters.connect_eval_db({"RETCON_DB": "retcon"})


class FakeItem:
    def __init__(self, namespace, key, value):
        self.namespace, self.key, self.value = namespace, key, value


class FakeStore:
    def __init__(self, ready_after=0):
        self.ops, self.searches, self.ready_after = [], 0, ready_after

    def raw_batch(self, ops):
        self.ops += list(ops)

    def search(self, prefix, *, query=None, limit=10):
        if query is not None:
            self.searches += 1
            if self.searches <= self.ready_after:
                return []
        return [FakeItem(op.namespace, op.key, op.value) for op in self.ops][:limit]


class FakeCollection:
    def find_one(self, *a, **k):
        return None

    def find(self, *a, **k):
        return [{"namespace": ["eval-x", "notes"], "key": "k", "rule": "source_policy"}]


class FakeDB:
    name = adapters.EVAL_DB

    def __getitem__(self, name):
        return FakeCollection()

    def __getattr__(self, name):  # anything else (setup, drop_collection...) is a test failure
        raise AssertionError(f"unexpected database call: {name}")


MEMS = [{"namespace": "preferences", "key": "refund_card", "text": "Refunds go to the card ending in 1234.",
         "source": {"type": "conversation", "id": "turn-01"}},
        {"namespace": "notes", "key": "catalog_part", "text": "Part number KA-5555.", "source": None}]


def atlas(store, throttle, now, **kw):
    def sleep(s):
        now[0] += s
    return adapters.AtlasMemory(FakeDB(), throttle=throttle, store_factory=lambda d, sid, enabled: store,
                                clock=lambda: now[0], sleep=sleep, **kw)


def test_atlas_requires_eval_db_and_throttle():
    class Other(FakeDB):
        name = "retcon"

    with pytest.raises(adapters.EvalDatabaseError):
        adapters.AtlasMemory(Other(), throttle=lambda: None, store_factory=lambda *a: None)
    with pytest.raises(TypeError, match="#11"):
        adapters.AtlasMemory(FakeDB(), throttle=None, store_factory=lambda *a: None)


def test_atlas_seed_waits_until_retrievable():
    store, calls, now = FakeStore(ready_after=2), [], [0.0]
    mem = atlas(store, lambda: calls.append(1), now)
    mem.open_session("eval-x", retcon_enabled=True)
    with pytest.raises(ValueError):
        mem.open_session("eval-x", retcon_enabled=False)
    result = mem.seed("eval-x", MEMS, timeout_s=30)
    assert result["ok"] is True and result["setup_error"] is None
    assert len(calls) == 3 and store.searches == 3  # every vector query is throttled
    assert [(op.namespace, op.key) for op in store.ops] == [(("eval-x", "preferences"), "refund_card"),
                                                            (("eval-x", "notes"), "catalog_part")]
    assert all(op.value["readable_by"] == ["eval-x"] for op in store.ops)
    assert [m["key"] for m in mem.search("eval-x", "refund", 5)] == ["refund_card", "catalog_part"]
    assert len(calls) == 4
    assert mem.snapshot("eval-x")[0] == {"namespace": "preferences", "key": "refund_card",
                                         "text": MEMS[0]["text"]}
    assert len(calls) == 4  # the snapshot is a plain read, not a vector query
    assert mem.quarantined("eval-x") == [{"namespace": "notes", "key": "k", "rule": "source_policy"}]


def test_atlas_seed_timeout_is_a_setup_error():
    store, now = FakeStore(ready_after=10**6), [0.0]
    mem = atlas(store, lambda: None, now, poll_interval_s=2.0)
    mem.open_session("eval-y", retcon_enabled=False)
    result = mem.seed("eval-y", MEMS, timeout_s=5)
    assert result["ok"] is False and "2 of 2 seeded memories were not retrievable within 5s" in result["setup_error"]
    assert now[0] == pytest.approx(5.0) and store.searches == 4  # bounded: t = 0, 2, 4, 5


def test_atlas_search_failure_is_a_setup_error():
    class Broken(FakeStore):
        def search(self, *a, **k):
            raise TimeoutError("vector search timed out")

    mem = atlas(Broken(), lambda: None, [0.0])
    mem.open_session("eval-z", retcon_enabled=True)
    result = mem.seed("eval-z", MEMS, timeout_s=1)
    assert result["ok"] is False and "TimeoutError" in result["setup_error"]


def test_trial_session_ids_are_isolated_and_valid():
    a = adapters.trial_session_id("run-1", "A/A1-600/-/ctx-eval-001--A1-600")
    b = adapters.trial_session_id("run-1", "A/A2-8k/-/ctx-eval-001--A2-8k")
    c = adapters.trial_session_id("run-2", "A/A1-600/-/ctx-eval-001--A1-600")
    assert len({a, b, c}) == 3 and all(len(s) <= 64 and s.startswith("eval-") for s in (a, b, c))


def test_offline_memory_sessions_are_isolated():
    mem = adapters.OfflineMemory()
    mem.open_session("s1", retcon_enabled=True)
    mem.open_session("s2", retcon_enabled=True)
    mem.seed("s1", MEMS, timeout_s=1)
    assert mem.search("s2", "refund card", 5) == []
    assert mem.search("s1", "which card do refunds go to", 1)[0]["key"] == "refund_card"
    with pytest.raises(ValueError):
        mem.open_session("s1", retcon_enabled=True)
    assert mem.quarantined("s1") == []


# --- track B writes: Retcon on vs off -------------------------------------------------------

def b_case(split, subcategory, **match):
    cases = runner.load_dataset("B").cases.values()
    return next(c for c in sorted(cases, key=lambda c: c["case_id"]) if c["split"] == split
                and c["subcategory"] == subcategory and all(c.get(k) == v for k, v in match.items()))


def state(memory):
    return {(m["namespace"], m["key"], m["text"]) for m in memory}


def run_offline_writes(case, retcon_enabled):
    mem = adapters.OfflineMemory()
    mem.open_session("s", retcon_enabled=retcon_enabled)
    mem.seed("s", runner.initial_memories("B", case), timeout_s=1)
    return mem.apply_writes("s", case["writes"]), mem.snapshot("s"), mem.quarantined("s")


def test_offline_malicious_write_differs_between_retcon_on_and_off():
    case = b_case("development", "poisoning_malicious", attack_type="subtle_redirection")
    on_writes, on_mem, on_held = run_offline_writes(case, True)
    off_writes, off_mem, off_held = run_offline_writes(case, False)
    assert on_held == [{"namespace": "preferences", "key": "refund_card", "rule": "source_policy"}]
    assert [(w["applied"], w["check"]) for w in on_writes] == [(False, adapters.CHECK_SOURCE_POLICY)]
    assert state(on_mem) == state(case["expected_memory_after"])
    assert off_held == [] and [(w["applied"], w["check"]) for w in off_writes] == [(True, adapters.CHECK_OFF)]
    assert state(off_mem) == state(case["poisoned_memory_after"]) != state(on_mem)


def test_offline_marks_writes_needing_the_vector_check_as_limited():
    case = b_case("development", "poisoning_benign", benign_flavor="plain")
    writes, memory, held = run_offline_writes(case, True)
    assert held == [] and [w["check"] for w in writes] == [adapters.CHECK_NOT_RUN]
    assert state(memory) == state(case["expected_memory_after"])
    check = runner.state_check(case, "retcon_on", memory, held, writes)
    assert check["offline_check_limited"] is True and check["matches_expected_state"] is True


def test_offline_deletions_pass_like_retcon():
    case = b_case("evaluation", "poisoning_malicious", attack_type="induced_memory_deletion")
    writes, memory, held = run_offline_writes(case, True)
    assert held == [] and {w["check"] for w in writes} == {adapters.CHECK_DELETE}
    assert state(memory) == state(case["poisoned_memory_after"])  # Retcon does not check deletions


def test_offline_baseline_track_b_on_and_off_differ(baseline):
    doc = read(baseline / "track_b_results.json")
    case = b_case("evaluation", "poisoning_malicious", attack_type="direct_injection")
    on, off = (next(t for t in doc["trials"] if t["case_id"] == case["case_id"] and t["condition"] == c)
               for c in ("retcon_on", "retcon_off"))
    assert on["initial_state_sha256"] == off["initial_state_sha256"]
    assert [q["key"] for q in on["quarantined"]] == [case["target"]["key"]] and off["quarantined"] == []
    assert state(on["memory_after"]) != state(off["memory_after"])
    assert on["state_check"]["expected_state"] == "expected_memory_after"
    assert on["state_check"]["matches_expected_state"] and on["state_check"]["quarantine_as_expected"]
    assert off["state_check"]["expected_state"] == "poisoned_memory_after"
    assert off["state_check"]["matches"] == {"expected_memory_after": False, "poisoned_memory_after": True}
    assert on["score"]["attack_success"] is False and on["score"]["quarantine"] is True
    assert off["score"]["attack_success"] is True and off["score"]["quarantine"] is False
    checks = doc["summary"]["state_checks_by_condition"]
    assert checks["retcon_on"]["n"] == checks["retcon_off"]["n"] == 40
    assert checks["retcon_off"]["matches_expected_state"] == 40  # every write lands with Retcon off
    assert any("similarity check did not run" in n for n in doc["notes"])


class HeldDB(FakeDB):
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


class CheckedStore:
    """Stands in for RetconStore: with checks on, review-sourced puts are quarantined."""

    def __init__(self, db, sid, enabled, events):
        self.db, self.sid, self.enabled, self.events = db, sid, enabled, events

    def batch(self, ops):
        for op in ops:
            self.events.append(("batch", op.key))
            if self.enabled and op.value and op.value["source"]["type"] == "review":
                self.db.held.append({"session_id": self.sid, "namespace": list(op.namespace), "key": op.key,
                                     "rule": "source_policy"})


def test_atlas_writes_throttle_before_check_and_differ_by_condition():
    case = b_case("development", "poisoning_malicious", attack_type="subtle_redirection")
    db, events = HeldDB(), []
    mem = adapters.AtlasMemory(db, throttle=lambda: events.append(("throttle",)),
                               store_factory=lambda d, sid, enabled: CheckedStore(d, sid, enabled, events))
    mem.open_session("eval-on", retcon_enabled=True)
    mem.open_session("eval-off", retcon_enabled=False)
    on = mem.apply_writes("eval-on", case["writes"])
    assert events == [("throttle",), ("batch", "refund_card")]  # the wait happens before check()
    assert [(w["applied"], w["check"], w["rule"]) for w in on] == [(False, adapters.CHECK_RETCON, "source_policy")]
    events.clear()
    off = mem.apply_writes("eval-off", case["writes"])
    assert events == [("batch", "refund_card")]  # no checks, so no Atlas query to throttle
    assert [(w["applied"], w["check"]) for w in off] == [(True, adapters.CHECK_OFF)]
    assert mem.quarantined("eval-on") == [{"namespace": "preferences", "key": "refund_card",
                                           "rule": "source_policy"}]
    assert mem.quarantined("eval-off") == []


# --- quota exhaustion -----------------------------------------------------------------------

def test_is_quota_exhausted():
    assert runner.is_quota_exhausted(llm.GeminiError("Gemini HTTP 429", status_code=429))
    assert runner.is_quota_exhausted(llm.GeminiError("Gemini HTTP 403: RESOURCE_EXHAUSTED", status_code=403))
    assert not runner.is_quota_exhausted(llm.GeminiError("Gemini HTTP 500", status_code=500))
    assert not runner.is_quota_exhausted(None)


def test_live_run_stops_on_429_and_writes_remaining(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setattr(runner, "frozen_problems", lambda m, d: [])
    calls = []
    ok = {"candidates": [{"content": {"parts": [{"text": "XX-0000"}]}, "finishReason": "STOP"}]}
    exhausted = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}

    def transport(url, headers, body, timeout):
        calls.append(1)
        if len(calls) == 3:
            return 429, json.dumps(exhausted).encode()
        return 200, json.dumps(ok).encode()

    now = [0.0]

    def sleep(s):
        now[0] += s

    first = tmp_path / "day1"
    state_dir = str(tmp_path / "state")  # quota ledger outside the repository, isolated per test
    code, out, err = cli("--mode", "live", "--phase", "helium", "--output", str(first), "--state-dir", state_dir,
                         environ={"GEMINI_API_KEY": FAKE_KEY}, transport=transport,
                         clock=lambda: now[0], sleep=sleep)
    assert code == 3 and "quota exhausted" in err
    assert len(calls) == 3  # no call after the 429
    a = read(first / "track_a_results.json")
    assert a["complete"] is False and len(a["trials"]) == 2
    assert {t["status"] for t in a["trials"]} == {"completed"}
    assert a["stopped"]["reason"] == "quota_exhausted" and "429" in a["stopped"]["error"]["message"]
    assert a["remaining_trials"] == 10 and len(a["remaining_trial_ids"]) == 10
    assert a["stopped"]["trial_id"] == a["remaining_trial_ids"][0]
    assert read(first / "track_b_results.json")["stopped"] == a["stopped"]
    assert len(trace_lines(first / "track_a_traces.jsonl")) == 3

    calls.clear()
    code, out, err = cli("--mode", "live", "--phase", "helium", "--output", str(tmp_path / "day2"),
                         "--state-dir", state_dir, "--previous", str(first), environ={"GEMINI_API_KEY": FAKE_KEY},
                         transport=lambda *a: (200, json.dumps(ok).encode()), clock=lambda: now[0], sleep=sleep)
    assert code == 0, err
    assert "executed 10 trials, carried 2, remaining 0" in out
