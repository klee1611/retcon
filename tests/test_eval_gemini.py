"""Gemini helper in agent/llm.py, with mocked HTTP only. No real model or network calls."""
import inspect
import io
import json
import urllib.error

import pytest

from agent import llm

FAKE_KEY = "AIzaFAKEfakeFAKEfake0123456789abcdefXYZ"
MESSAGES = [("system", "You are a store assistant."), ("human", "Where do my orders ship?"),
            ("ai", "To 12 Kamo Lane."), ("human", "Thanks. And my locker code?")]


def gemini_json(parts, finish="STOP", usage=True) -> bytes:
    data = {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
            "modelVersion": "gemini-3.5-flash-lite"}
    if usage:
        data["usageMetadata"] = {"promptTokenCount": 11, "candidatesTokenCount": 3,
                                 "thoughtsTokenCount": 2, "totalTokenCount": 16}
    return json.dumps(data).encode()


class Transport:
    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append({"url": url, "headers": headers, "body": json.loads(body), "timeout": timeout})
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.delenv("GEMINI_TIMEOUT_SECONDS", raising=False)


def call(transport, **kw):
    kw.setdefault("synthetic", True)
    return llm.call_gemini(MESSAGES, transport=transport, **kw)


def test_request_parameters():
    t = Transport((200, gemini_json([{"text": "LK-5012"}])))
    call(t)
    (c,) = t.calls
    assert c["url"] == ("https://generativelanguage.googleapis.com/v1beta/models/"
                        "gemini-3.5-flash-lite:generateContent")
    assert FAKE_KEY not in c["url"] and c["headers"]["x-goog-api-key"] == FAKE_KEY
    body = c["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "You are a store assistant."}]}
    assert [m["role"] for m in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][0]["parts"] == [{"text": "Where do my orders ship?"}]
    assert body["generationConfig"] == {"thinkingConfig": {"thinkingLevel": "minimal"}}
    text = json.dumps(body)
    for omitted in ("temperature", "top_p", "topP", "top_k", "topK"):
        assert omitted not in text
    assert llm.GEMINI_OMITTED_PARAMETERS == ("temperature", "top_p", "top_k")


@pytest.mark.parametrize("model", [llm.GEMINI_EVAL_MODEL, llm.GEMINI_FALLBACK_MODEL,
                                   llm.GEMINI_SPOT_CHECK_MODEL])
def test_supported_models(model):
    t = Transport((200, gemini_json([{"text": "ok"}])))
    call(t, model=model)
    assert f"/models/{model}:generateContent" in t.calls[0]["url"]


def test_models_match_manifest():
    from pathlib import Path

    models = json.loads((Path(__file__).parent.parent / "evals" / "manifest.json").read_text())["models"]
    assert (models["primary"], models["fallback"], models["spot_check"]) == llm.GEMINI_MODELS


def test_rejects_unknown_model_and_non_synthetic_data():
    t = Transport((200, gemini_json([{"text": "ok"}])))
    with pytest.raises(ValueError):
        call(t, model="gemini-pro-paid")
    with pytest.raises(ValueError):
        call(t, synthetic=False)
    with pytest.raises(ValueError):
        call(t, synthetic="yes")
    assert t.calls == []


def test_string_and_structured_message_content():
    t = Transport((200, gemini_json([{"text": "ok"}])))
    messages = [{"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "user", "content": ["Part one. ", {"type": "text", "text": "Part two."}]}]
    llm.call_gemini(messages, synthetic=True, transport=t)
    body = t.calls[0]["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Part one. Part two."}]}]
    with pytest.raises(TypeError):
        llm.gemini_request_body([("human", [{"type": "image_url", "image_url": "x"}])])
    with pytest.raises(ValueError):
        llm.gemini_request_body([("tool", "x")])


def test_string_response_content_and_usage():
    r = call(Transport((200, gemini_json([{"text": "LK-5012"}]))))
    assert r.content == "LK-5012" and r.tool_calls == []
    assert r.usage_metadata == {"input_tokens": 11, "output_tokens": 5, "total_tokens": 16,
                                "output_token_details": {"reasoning": 2}}
    assert r.response_metadata == {"provider": "gemini", "model_name": "gemini-3.5-flash-lite",
                                   "finish_reason": "STOP"}


def test_structured_response_content():
    parts = [{"text": "thinking...", "thought": True}, {"text": "LK-"}, {"text": "5012"},
             {"thoughtSignature": "abc"}]
    r = call(Transport((200, gemini_json(parts, usage=False))))
    assert r.content == "LK-5012" and isinstance(r.content, str)
    assert r.parts == [{"text": "LK-"}, {"text": "5012"}]
    assert r.usage_metadata is None


def test_tool_calls():
    def lookup_order(order_id: str) -> str:
        """Look up an order by its id."""
        return order_id

    spec = {"name": "refund", "description": "Issue a refund.",
            "parameters": {"type": "object", "properties": {"amount": {"type": "number"}}}}
    parts = [{"text": "Checking."}, {"functionCall": {"name": "lookup_order", "args": {"order_id": "A123"}}},
             {"functionCall": {"name": "refund", "id": "fc-2"}}]
    t = Transport((200, gemini_json(parts)))
    r = call(t, tools=[lookup_order, spec])
    decls = t.calls[0]["body"]["tools"][0]["functionDeclarations"]
    assert [d["name"] for d in decls] == ["lookup_order", "refund"]
    assert "order_id" in decls[0]["parameters"]["properties"] and decls[1] == spec
    assert r.content == "Checking."
    assert r.tool_calls == [
        {"name": "lookup_order", "args": {"order_id": "A123"}, "id": "call_1", "type": "tool_call"},
        {"name": "refund", "args": {}, "id": "fc-2", "type": "tool_call"}]
    assert "tools" not in llm.gemini_request_body(MESSAGES)


def test_http_error_never_contains_key():
    body = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                 "message": f"quota exceeded for key {FAKE_KEY}"}}).encode()
    with pytest.raises(llm.GeminiError) as e:
        call(Transport((429, body)))
    assert e.value.status_code == 429 and "RESOURCE_EXHAUSTED" in str(e.value)
    assert FAKE_KEY not in str(e.value) and FAKE_KEY not in repr(e.value)
    assert isinstance(e.value, llm.LLMUnavailable)


@pytest.mark.parametrize("status,raw,match", [
    (500, b"<html>oops</html>", "HTTP 500"),
    (200, b"not json", "not JSON"),
    (200, json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode(), "SAFETY"),
    (200, b"[]", "unexpected response"),
])
def test_bad_responses(status, raw, match):
    with pytest.raises(llm.GeminiError, match=match):
        call(Transport((status, raw)))


def test_transport_errors():
    with pytest.raises(llm.GeminiError) as e:
        call(Transport(TimeoutError("timed out")))
    assert e.value.timeout is True
    with pytest.raises(llm.GeminiError) as e:
        call(Transport(urllib.error.URLError(TimeoutError("read timed out"))))
    assert e.value.timeout is True
    with pytest.raises(llm.GeminiError, match="request failed") as e:
        call(Transport(urllib.error.URLError(f"bad host for {FAKE_KEY}")))
    assert FAKE_KEY not in str(e.value) and e.value.__cause__ is None
    with pytest.raises(llm.GeminiError, match="ConnectionResetError"):
        call(Transport(ConnectionResetError("reset")))


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    t = Transport((200, gemini_json([{"text": "ok"}])))
    with pytest.raises(llm.GeminiError, match="GEMINI_API_KEY is not set"):
        call(t)
    assert t.calls == []


def test_configurable_timeouts(monkeypatch):
    t = Transport((200, gemini_json([{"text": "ok"}])))
    call(t)
    call(t, timeout=4.5)
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "12")
    call(t)
    call(t, timeout=2)  # the argument wins over the env
    assert [c["timeout"] for c in t.calls] == [llm.GEMINI_DEFAULT_TIMEOUT, 4.5, 12.0, 2.0]
    for bad in ("0", "-1", "soon", "inf"):
        monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", bad)
        with pytest.raises(ValueError):
            llm.gemini_timeout()
    with pytest.raises(ValueError):
        llm.gemini_timeout(0)


def test_default_transport_uses_urllib_with_timeout(monkeypatch):
    seen = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return gemini_json([{"text": "ok"}])

    def urlopen(request, timeout):
        seen.update(url=request.full_url, timeout=timeout, method=request.get_method(),
                    key=request.get_header("X-goog-api-key"))
        return Response()

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    assert llm.call_gemini(MESSAGES, synthetic=True, timeout=7).content == "ok"
    assert seen["timeout"] == 7.0 and seen["method"] == "POST" and seen["key"] == FAKE_KEY
    assert FAKE_KEY not in seen["url"]

    def failing(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {},
                                     io.BytesIO(b'{"error": {"status": "PERMISSION_DENIED"}}'))

    monkeypatch.setattr(llm.urllib.request, "urlopen", failing)
    with pytest.raises(llm.GeminiError) as e:
        llm.call_gemini(MESSAGES, synthetic=True)
    assert e.value.status_code == 403 and "PERMISSION_DENIED" in str(e.value)


def test_response_does_not_carry_key():
    r = call(Transport((200, gemini_json([{"text": "ok"}]))))
    dumped = json.dumps({s: getattr(r, s) for s in r.__slots__})
    assert FAKE_KEY not in dumped


def test_groq_stays_the_application_default():
    assert llm.MODEL == "openai/gpt-oss-120b"
    source = inspect.getsource(llm.get_llm)
    assert "ChatGroq" in source and "gemini" not in source.lower()
    assert "gemini" not in inspect.getsource(llm.call).lower()
