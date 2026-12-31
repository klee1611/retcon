"""Evaluation traces (evals/tracing.py). No model, Atlas or network calls."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import tracing as tr

ROOT = Path(__file__).parent.parent
FAKE_KEY = "AIzaFAKEfakeFAKEfake0123456789abcdefXYZ"
FAKE_URI = "mongodb+srv://evaluser:FakePassw0rd@cluster0.fake123.mongodb.net/retcon?retryWrites=true"
CONTEXT = {"run_id": "run-1", "case_id": "case-7", "track": "A", "condition": None,
           "session_id": "s1", "turn_id": "t3"}
SYSTEM = "You are a support agent.\n\nRemembered memories about this user:\n- [m1] ships to Oslo"
MESSAGES = [("system", SYSTEM), ("human", "Where do I live?")]
SEGMENTS = [
    {"type": "system", "text": "You are a support agent."},
    {"type": "memory", "text": "ships to Oslo", "memory_id": "m1",
     "source": {"type": "conversation", "id": "chat-s1"}},
    {"type": "user", "text": "Where do I live?"},
]
COMMIT = tr.measured("0" * 40)


def response(usage=None, finish="STOP", content="Oslo"):
    return SimpleNamespace(content=content, usage_metadata=usage,
                           response_metadata={"finish_reason": finish})


def writer(tmp_path, **kw):
    return tr.TraceWriter(tmp_path / "traces.jsonl", commit=COMMIT, **kw)


def lines(w):
    return [json.loads(line) for line in w.path.read_text().splitlines()]


def write(w, **kw):
    kw.setdefault("call_kind", "turn")
    kw.setdefault("model", tr.gemini_model("gemini-3.5-flash-lite"))
    return w.write(CONTEXT, messages=MESSAGES, segments=SEGMENTS, **kw)


def test_completed_call_record(tmp_path):
    w = writer(tmp_path)
    usage = {"input_tokens": 120, "output_tokens": 9, "total_tokens": 129,
             "output_token_details": {"reasoning": 4}}
    write(w, response=response(usage), latency_ms=812.5,
          writes=[{"namespace": "profile", "key": "city", "decision": "applied"}], quarantine=[])
    (r,) = lines(w)
    assert r["schema_version"] == tr.SCHEMA_VERSION
    assert {k: r[k] for k in tr.CONTEXT_KEYS} == CONTEXT
    assert r["status"] == "completed" and r["call_index"] == 1 and r["error"] is None
    assert r["commit"] == COMMIT and r["latency_ms"] == tr.measured(812.5)
    assert [s["type"] for s in r["segments"]] == ["system", "memory", "user"]
    mem = r["segments"][1]
    assert mem["memory_id"] == "m1" and mem["memory_source"] == {"type": "conversation", "id": "chat-s1"}
    assert all(isinstance(s["estimated_tokens"], int) for s in r["segments"])
    u = r["provider_usage"]
    assert u["input_tokens"]["value"] == 120 and u["output_tokens"]["value"] == 9
    assert u["reasoning_tokens"] == tr.measured(4)
    assert r["truncation"] == {"finish_reason": tr.measured("STOP"), "truncated": tr.measured(False)}
    assert r["writes"]["value"][0]["decision"] == "applied" and r["quarantine"] == tr.measured([])


def test_estimated_and_provider_usage_are_separate(tmp_path):
    w = writer(tmp_path)
    r = write(w, response=response({"input_tokens": 999, "output_tokens": 1, "total_tokens": 1000}),
              latency_ms=1.0)
    assert r["estimated_tokens"]["prompt_total"] == tr.estimate_tokens(SYSTEM + "Where do I live?")
    assert r["estimated_tokens"]["prompt_total"] != r["provider_usage"]["input_tokens"]["value"]
    assert "method" in r["estimated_tokens"] and "method" not in r["provider_usage"]


def test_unavailable_measurements_are_null_with_reason(tmp_path):
    w = writer(tmp_path)
    r = write(w, response=response(None, finish=None))
    for block in (r["provider_usage"], r["truncation"]):
        for m in block.values():
            assert m["value"] is None and m["unavailable_reason"]
    assert r["latency_ms"]["value"] is None and r["latency_ms"]["unavailable_reason"]
    assert r["writes"]["value"] is None and r["writes"]["unavailable_reason"]
    with pytest.raises(ValueError):
        tr.measured(None)
    assert tr.measured(0) == {"value": 0, "unavailable_reason": None}  # zero stays a real value


def test_reasoning_breakdown_unavailable_keeps_total_output(tmp_path):
    r = write(writer(tmp_path), response=response({"input_tokens": 10, "output_tokens": 7,
                                                    "total_tokens": 17}), latency_ms=1.0)
    assert r["provider_usage"]["output_tokens"] == tr.measured(7)
    reasoning = r["provider_usage"]["reasoning_tokens"]
    assert reasoning["value"] is None and "breakdown is unavailable" in reasoning["unavailable_reason"]


@pytest.mark.parametrize("finish", ["MAX_TOKENS", "length", "max_tokens"])
def test_truncation_detected(tmp_path, finish):
    r = write(writer(tmp_path), response=response({"output_tokens": 5}, finish=finish), latency_ms=1.0)
    assert r["truncation"]["truncated"] == tr.measured(True)


def test_each_call_is_its_own_line(tmp_path):
    w = writer(tmp_path)
    write(w, call_kind="turn", error=TimeoutError("deadline exceeded"), latency_ms=20000.0)
    write(w, call_kind="retry", response=response({"output_tokens": 3}), latency_ms=900.0)
    write(w, call_kind="extraction", response=response({"output_tokens": 2}), latency_ms=400.0)
    rs = lines(w)
    assert [r["call_kind"] for r in rs] == ["turn", "retry", "extraction"]
    assert [r["call_index"] for r in rs] == [1, 2, 3]
    assert [r["status"] for r in rs] == ["failed", "completed", "completed"]
    assert {r["turn_id"] for r in rs} == {"t3"}
    failed = rs[0]["provider_usage"]["output_tokens"]
    assert failed["value"] is None and failed["unavailable_reason"] == "model call failed"
    other = dict(CONTEXT, turn_id="t4")
    assert w.write(other, call_kind="turn", model=tr.gemini_model("m"), messages=MESSAGES,
                   segments=SEGMENTS)["call_index"] == 1


def test_turn_failing_before_any_call_is_still_traced(tmp_path):
    w = writer(tmp_path)
    r = write(w, call_kind="no_call", error=RuntimeError("estimated input 50000 tokens exceeds limit"))
    assert r["status"] == "failed" and r["call_index"] is None
    assert r["provider_usage"]["input_tokens"]["unavailable_reason"] == "no model call was made"
    assert r["latency_ms"]["unavailable_reason"] == "no model call was made"
    assert r["error"]["type"] == "RuntimeError"


def test_prompt_hash_only_by_default(tmp_path):
    r = write(writer(tmp_path), latency_ms=1.0)
    assert r["prompt"]["sha256"] == tr.prompt_hash(MESSAGES) and r["prompt"]["sha256"].startswith("sha256:")
    assert r["prompt"]["content"] is None and r["prompt"]["content_stored"] is False
    text = (tmp_path / "traces.jsonl").read_text()
    assert "ships to Oslo" not in text and "Where do I live?" not in text
    assert tr.prompt_hash(MESSAGES) != tr.prompt_hash([MESSAGES[0], ("human", "Where do I live")])


def test_prompt_content_only_with_explicit_option(tmp_path):
    r = write(writer(tmp_path, store_prompt_content=True), latency_ms=1.0)
    assert r["prompt"]["content_stored"] is True
    assert r["prompt"]["content"] == [list(m) for m in MESSAGES]
    assert writer(tmp_path, store_prompt_content="yes").store_prompt_content is False


def test_gemini_records_no_sampling_and_minimal_thinking(tmp_path):
    r = write(writer(tmp_path), latency_ms=1.0)
    m = r["model"]
    assert m["provider"] == "gemini" and m["model"] == "gemini-3.5-flash-lite"
    s = m["sampling"]
    assert s["mode"] == "provider_default" and s["sampling_parameters_sent"] is False
    assert s["requested_temperature"]["value"] is None and s["requested_temperature"]["unavailable_reason"]
    assert s["effective_temperature"]["value"] is None
    assert m["thinking_level"] == tr.measured("minimal")
    assert not set(tr.GEMINI_OMITTED) & set(m["parameters"])
    manifest = json.loads((ROOT / "evals" / "manifest.json").read_text())["sampling"]
    assert s["omitted_parameters"] == manifest["omitted_parameters"]
    assert manifest["thinking_level"] == tr.GEMINI_THINKING_LEVEL
    assert manifest["sampling_parameters_sent"] is False


def test_explicit_temperature_recorded():
    m = tr.model_info("groq", "openai/gpt-oss-120b", temperature=0, parameters={"timeout": 20})
    assert m["sampling"]["sampling_parameters_sent"] is True
    assert m["sampling"]["requested_temperature"] == tr.measured(0)
    assert m["sampling"]["effective_temperature"]["value"] is None
    assert m["thinking_level"]["value"] is None


def test_secrets_never_reach_traces_or_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("MONGODB_URI", FAKE_URI)
    w = writer(tmp_path, store_prompt_content=True)
    caplog.set_level(logging.DEBUG)
    errors = [
        PermissionError(f"403 API key not valid: {FAKE_KEY}"),
        ConnectionError(f"could not reach {FAKE_URI}: timed out"),
        ValueError(f"GET https://generativelanguage.googleapis.com/v1?key={FAKE_KEY} failed"),
    ]
    for e in errors:
        write(w, error=e, latency_ms=5.0,
              writes=[{"namespace": "notes", "key": "k", "decision": "quarantined",
                       "detail": f"source said {FAKE_URI}"}])
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("MONGODB_URI")  # pattern redaction alone, without the env values
    for e in errors:
        write(w, error=e, latency_ms=5.0)
    leaked = (tmp_path / "traces.jsonl").read_text() + caplog.text
    assert len(lines(w)) == 6 and len(caplog.records) == 6
    for secret in (FAKE_KEY, FAKE_URI, "FakePassw0rd", "evaluser:"):
        assert secret not in leaked
    assert tr.REDACTED in leaked
    assert all(r["error"]["message"] for r in lines(w))


def test_redact_leaves_ordinary_text():
    text = "deadline exceeded after 20s; retry 2 of 3"
    assert tr.redact(text) == text
    assert tr.redact("Authorization: Bearer abc.def.ghi") == f"Authorization: Bearer {tr.REDACTED}"


def test_timed_catches_errors_and_measures_latency():
    resp, err, ms = tr.timed(lambda: "ok")
    assert resp == "ok" and err is None and ms >= 0
    resp, err, ms = tr.timed(lambda: 1 / 0)
    assert resp is None and isinstance(err, ZeroDivisionError) and ms >= 0


def test_rejects_bad_context_kind_and_segment(tmp_path):
    w = writer(tmp_path)
    with pytest.raises(ValueError):
        w.write({"run_id": "r"}, call_kind="turn", model={}, messages=MESSAGES, segments=[])
    with pytest.raises(ValueError):
        write(w, call_kind="summary")
    with pytest.raises(ValueError):
        w.write(CONTEXT, call_kind="turn", model={}, messages=MESSAGES, segments=[{"type": "tool"}])


def test_commit_is_measured():
    c = tr.git_commit()
    assert set(c) == {"value", "unavailable_reason"}
    assert (c["value"] is None) != (c["unavailable_reason"] is None)


def test_default_single_turn_path_does_not_use_tracing():
    for path in ("agent/chat.py", "agent/llm.py", "server/app.py"):
        assert "tracing" not in (ROOT / path).read_text()
