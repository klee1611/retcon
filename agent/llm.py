"""The single place the LLM is created and called (tests monkeypatch `get_llm`).

The application uses Groq through `get_llm()`. The Gemini helper below (`call_gemini`) is
only for the evaluation runner: it is never used by `get_llm()` or `call()`.
"""
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

from retcon.state import session_llm_limit

MODEL = "openai/gpt-oss-120b"

# --- Gemini, for evaluation only (synthetic data, free tier) ---------------------
GEMINI_EVAL_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODEL = "gemini-3.1-flash-lite"
GEMINI_SPOT_CHECK_MODEL = "gemini-helium"
GEMINI_MODELS = (GEMINI_EVAL_MODEL, GEMINI_FALLBACK_MODEL, GEMINI_SPOT_CHECK_MODEL)
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_THINKING_LEVEL = "minimal"
GEMINI_OMITTED_PARAMETERS = ("temperature", "top_p", "top_k")  # provider default sampling
GEMINI_DEFAULT_TIMEOUT = 30.0  # seconds; env GEMINI_TIMEOUT_SECONDS or the timeout argument
_GEMINI_ROLES = {"human": "user", "user": "user", "ai": "model", "assistant": "model"}
_REDACTED = "[REDACTED]"


class LLMUnavailable(Exception):
    """The LLM call failed (timeout, rate limit, missing key...). Nothing was written."""


class GeminiError(LLMUnavailable):
    """A Gemini call failed. The message never contains the API key."""

    def __init__(self, message: str, *, status_code: int | None = None, timeout: bool = False,
                 retry_after: str | float | None = None, daily_quota: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.timeout = timeout
        self.retry_after = retry_after    # Retry-After header or RetryInfo.retryDelay, if given
        self.daily_quota = daily_quota    # a 429 whose QuotaFailure names a per-day quota


class GeminiResponse:
    """A Gemini reply in the shape LangChain messages use.

    content: the reply text (text parts joined; thought parts skipped), always a string.
    parts: the structured parts as returned (text and functionCall parts only).
    tool_calls: [{"name", "args", "id", "type": "tool_call"}].
    usage_metadata: {"input_tokens", "output_tokens", "total_tokens", "output_token_details":
    {"reasoning"}} with only the counts the provider reported, or None. output_tokens
    includes thinking tokens.
    response_metadata: {"provider", "model_name", "finish_reason"}.
    """

    __slots__ = ("content", "parts", "response_metadata", "tool_calls", "usage_metadata")

    def __init__(self, content, parts, tool_calls, usage_metadata, response_metadata):
        self.content = content
        self.parts = parts
        self.tool_calls = tool_calls
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata


def gemini_timeout(timeout: float | None = None) -> float:
    """The timeout argument, else env GEMINI_TIMEOUT_SECONDS, else the default. Must be > 0."""
    if timeout is None:
        raw = os.environ.get("GEMINI_TIMEOUT_SECONDS")
        if raw is None or not raw.strip():
            return GEMINI_DEFAULT_TIMEOUT
        try:
            timeout = float(raw)
        except ValueError:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be a number of seconds") from None
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Gemini timeout must be a positive number of seconds")
    return timeout


def _text_of(content) -> str:
    """Message content given as a string or as LangChain-style content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                out.append(block["text"])
            else:
                raise TypeError("only text content can be sent to Gemini")
        return "".join(out)
    raise TypeError("message content must be a string or a list of text blocks")


def _role_and_text(message) -> tuple[str, str]:
    if isinstance(message, tuple) and len(message) == 2:
        role, content = message
    elif isinstance(message, dict):
        role, content = message.get("role"), message.get("content")
    else:
        role, content = getattr(message, "type", None), getattr(message, "content", None)
    return role, _text_of(content)


def _tool_declaration(tool) -> dict:
    if isinstance(tool, dict) and "name" in tool:
        decl = {"name": tool["name"], "description": tool.get("description", "")}
        if tool.get("parameters"):
            decl["parameters"] = tool["parameters"]
        return decl
    from langchain_core.utils.function_calling import convert_to_openai_function

    fn = convert_to_openai_function(tool)
    decl = {"name": fn["name"], "description": fn.get("description", "")}
    if fn.get("parameters", {}).get("properties"):
        decl["parameters"] = fn["parameters"]
    return decl


def gemini_request_body(messages, tools=None) -> dict:
    """generateContent body. Sends no temperature, top_p or top_k; thinking level minimal."""
    system, contents = [], []
    for message in messages:
        role, text = _role_and_text(message)
        if role == "system":
            system.append(text)
        elif role in _GEMINI_ROLES:
            contents.append({"role": _GEMINI_ROLES[role], "parts": [{"text": text}]})
        else:
            raise ValueError(f"unsupported message role for Gemini: {role!r}")
    if not contents:
        raise ValueError("Gemini needs at least one user or model message")
    body = {"contents": contents,
            "generationConfig": {"thinkingConfig": {"thinkingLevel": GEMINI_THINKING_LEVEL}}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [_tool_declaration(t) for t in tools]}]
    return body


def parse_gemini_response(data) -> GeminiResponse:
    if not isinstance(data, dict):
        raise GeminiError("Gemini returned an unexpected response shape")
    candidates = data.get("candidates") or []
    if not candidates:
        blocked = (data.get("promptFeedback") or {}).get("blockReason")
        raise GeminiError(f"Gemini returned no candidates (block reason: {blocked or 'none given'})")
    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    raw_parts = (candidate.get("content") or {}).get("parts") or []
    texts, parts, tool_calls = [], [], []
    for part in raw_parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("functionCall"), dict):
            fc = part["functionCall"]
            args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
            tool_calls.append({"name": fc.get("name"), "args": args,
                               "id": fc.get("id") or f"call_{len(tool_calls) + 1}",
                               "type": "tool_call"})
            parts.append({"functionCall": {"name": fc.get("name"), "args": args}})
        elif isinstance(part.get("text"), str) and not part.get("thought"):
            texts.append(part["text"])
            parts.append({"text": part["text"]})
    usage = data.get("usageMetadata")
    usage_metadata = None
    if isinstance(usage, dict):
        prompt, candidates_n = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
        thoughts, total = usage.get("thoughtsTokenCount"), usage.get("totalTokenCount")
        usage_metadata = {}
        if prompt is not None:
            usage_metadata["input_tokens"] = prompt
        if candidates_n is not None:
            usage_metadata["output_tokens"] = candidates_n + (thoughts or 0)
        if total is not None:
            usage_metadata["total_tokens"] = total
        if thoughts is not None:
            usage_metadata["output_token_details"] = {"reasoning": thoughts}
    meta = {"provider": "gemini", "model_name": data.get("modelVersion"),
            "finish_reason": candidate.get("finishReason")}
    return GeminiResponse("".join(texts), parts, tool_calls, usage_metadata, meta)


def _scrub(text: str, key: str) -> str:
    text = str(text)
    if key:
        text = text.replace(key, _REDACTED)
    return text[:300]


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes, dict]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), dict(getattr(response, "headers", None) or {})
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(getattr(e, "headers", None) or {})


def _rate_limit_details(error, headers) -> tuple[str | None, bool]:
    """(retry-after, per-day quota) from a 429: the Retry-After header, else Gemini's
    RetryInfo.retryDelay; QuotaFailure violations whose quotaId names a per-day quota."""
    retry_after = None
    for k, v in (headers or {}).items():
        if str(k).lower() == "retry-after":
            retry_after = str(v)
    daily = False
    details = error.get("details") if isinstance(error, dict) else None
    for d in details if isinstance(details, list) else ():
        if not isinstance(d, dict):
            continue
        kind = str(d.get("@type", ""))
        if kind.endswith("RetryInfo") and retry_after is None and isinstance(d.get("retryDelay"), str):
            retry_after = d["retryDelay"]
        if kind.endswith("QuotaFailure"):
            for v in d.get("violations") or ():
                if isinstance(v, dict) and "perday" in str(v.get("quotaId", "")).lower():
                    daily = True
    return retry_after, daily


def call_gemini(messages, *, synthetic: bool, model: str = GEMINI_EVAL_MODEL, tools=None,
                timeout: float | None = None, transport=None) -> GeminiResponse:
    """One Gemini generateContent call with GEMINI_API_KEY. Raises GeminiError on failure.

    synthetic must be True: only synthetic evaluation data may go to a free hosted model.
    The key travels in the x-goog-api-key header (never in the URL) and is never logged,
    returned or included in an error message. `transport(url, headers, body, timeout)`
    returning (status, body bytes) or (status, body bytes, headers) replaces the HTTP call in
    tests. An HTTP 429 carries ``retry_after`` and ``daily_quota`` on the GeminiError; this
    function never retries (the evaluation runner does, within its quota).
    """
    if synthetic is not True:
        raise ValueError("only synthetic data may be sent to a free hosted model")
    if model not in GEMINI_MODELS:
        raise ValueError(f"model must be one of {GEMINI_MODELS}")
    seconds = gemini_timeout(timeout)
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key.strip():
        raise GeminiError("GEMINI_API_KEY is not set")
    body = json.dumps(gemini_request_body(messages, tools)).encode()
    url = GEMINI_ENDPOINT.format(model=urllib.parse.quote(model, safe=""))
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    try:
        result = (transport or _urllib_transport)(url, headers, body, seconds)
    except TimeoutError:
        raise GeminiError(f"Gemini request timed out after {seconds:g}s", timeout=True) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, TimeoutError):
            raise GeminiError(f"Gemini request timed out after {seconds:g}s", timeout=True) from None
        raise GeminiError(f"Gemini request failed: {_scrub(e.reason, key)}") from None
    except OSError as e:
        raise GeminiError(f"Gemini request failed: {type(e).__name__}: {_scrub(e, key)}") from None
    status, raw = result[0], result[1]
    response_headers = result[2] if len(result) > 2 else None
    try:
        data = json.loads(raw or b"null")
    except ValueError:
        data = None
    if status != 200:
        error = (data or {}).get("error") if isinstance(data, dict) else None
        detail = ""
        if isinstance(error, dict):
            words = [str(error[k]) for k in ("status", "message") if error.get(k)]
            detail = (": " + " ".join(words)) if words else ""
        retry_after, daily = _rate_limit_details(error, response_headers) if status == 429 else (None, False)
        raise GeminiError(f"Gemini HTTP {status}{_scrub(detail, key)}", status_code=status,
                          retry_after=retry_after, daily_quota=daily)
    if data is None:
        raise GeminiError("Gemini returned a response that is not JSON")
    return parse_gemini_response(data)


class SessionQuotaExhausted(Exception):
    """The session used all of its LLM calls (env SESSION_LLM_CALLS)."""


def get_llm():
    from langchain_groq import ChatGroq

    load_dotenv()
    return ChatGroq(model=MODEL, temperature=0, timeout=20)


def count_call(db, session_id: str) -> None:
    """Atomically take one call from the session's quota, or raise SessionQuotaExhausted."""
    res = db["sessions"].update_one(
        {"_id": session_id, "llm_calls_used": {"$lt": session_llm_limit()}},
        {"$inc": {"llm_calls_used": 1}})
    if res.matched_count == 0:
        raise SessionQuotaExhausted(session_id)


def call(db, session_id: str, messages, tools=None):
    """One counted LLM call. Any failure becomes LLMUnavailable."""
    count_call(db, session_id)
    try:
        model = get_llm()
        if tools:
            model = model.bind_tools(tools)
        return model.invoke(messages)
    except Exception as e:
        raise LLMUnavailable(f"{type(e).__name__}: {e}") from e
