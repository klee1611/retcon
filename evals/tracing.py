"""Per-model-call JSONL traces for evaluation turns (schema version 1).

One JSONL line per model call, including retries and extraction calls. Each line carries
the turn's run, case, track, condition, session and turn ids, so a turn is the group of
lines with the same ids. A turn that fails before any model call is still recorded once,
with ``call_kind`` "no_call".

- Measurements that may be missing are ``{"value": ..., "unavailable_reason": ...}``:
  a missing value is null with a reason, never zero.
- ``estimated_tokens`` (offline chars/4 estimate) and ``provider_usage`` (what the
  provider reported) are separate blocks and are never mixed.
- The assembled prompt is always hashed (sha256 of canonical JSON of the messages). Its
  content is stored only when ``TraceWriter(store_prompt_content=True)`` is set, which is
  meant for local runs on synthetic data. The default is hash only.
- Every string in a record, and every logged error, passes through ``redact``.
- ``mode`` is "offline" (stub replies, no model was called) or "live"; the evaluation
  runner always sets it.

Traces measure what went into and out of each call. They do not fix or prevent context rot.
Nothing here calls a model, Atlas or the network; it is not used by the app's default
single-turn path.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from agent.transcript import estimate_tokens

SCHEMA_VERSION = 1
CONTEXT_KEYS = ("run_id", "case_id", "track", "condition", "session_id", "turn_id")
CALL_KINDS = ("turn", "retry", "extraction", "no_call")
SEGMENT_TYPES = ("system", "memory", "history", "external", "user")
GEMINI_OMITTED = ("temperature", "top_p", "top_k")
GEMINI_THINKING_LEVEL = "minimal"
MODES = ("offline", "live")  # offline: stub replies, never a real model call
REDACTED = "[REDACTED]"
log = logging.getLogger(__name__)

_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|URI|DSN|CREDENTIAL", re.IGNORECASE)
_SECRET_PATTERNS = [  # (pattern, replacement); groups keep the non-secret prefix
    (re.compile(r"mongodb(?:\+srv)?://[^\s\"'<>]+", re.IGNORECASE), REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), REDACTED),
    (re.compile(r"\b(?:gsk|sk|xai)[-_][0-9A-Za-z_\-]{16,}"), REDACTED),
    (re.compile(r"(?i)\b(bearer\s+)[^\s\"']+"), rf"\1{REDACTED}"),
    (re.compile(r"(?i)([?&](?:key|api_key|token)=)[^&\s\"']+"), rf"\1{REDACTED}"),
    (re.compile(r"(?i)\b((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s,;\"']+"),
     rf"\1{REDACTED}"),
]
_TRUNCATED = {"length", "max_tokens", "MAX_TOKENS"}


def measured(value, reason: str | None = None) -> dict:
    """A measurement: the value, or null with the reason it is unavailable."""
    if value is None and not reason:
        raise ValueError("an unavailable measurement needs a reason")
    return {"value": value, "unavailable_reason": None if value is not None else reason}


def redact(text: str) -> str:
    """Remove values of secret-looking env vars and known secret formats from text."""
    for name, value in os.environ.items():
        if _SECRET_ENV.search(name) and len(value) >= 8:
            text = text.replace(value, REDACTED)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _redact_all(obj):
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: _redact_all(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_redact_all(v) for v in obj]
    return obj


def prompt_hash(messages) -> str:
    canonical = json.dumps([[role, text] for role, text in messages], ensure_ascii=False,
                           separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def git_commit() -> dict:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=5, check=True)
        return measured(out.stdout.strip())
    except (OSError, subprocess.SubprocessError) as e:
        return measured(None, f"git rev-parse failed: {type(e).__name__}")


def model_info(provider: str, model: str, *, temperature: float | None = None,
               effective_temperature: float | None = None, thinking_level: str | None = None,
               parameters: dict | None = None) -> dict:
    """Provider, model and the parameters actually sent. No temperature means none was sent."""
    sent = temperature is not None
    return {
        "provider": provider, "model": model, "parameters": dict(parameters or {}),
        "sampling": {
            "mode": "explicit" if sent else "provider_default",
            "sampling_parameters_sent": sent,
            "requested_temperature": measured(temperature, "not sent: provider default sampling"),
            "effective_temperature": measured(
                effective_temperature, "provider does not report the effective temperature"),
        },
        "thinking_level": measured(thinking_level, "no thinking level was sent"),
    }


def gemini_model(model: str) -> dict:
    """Gemini as the manifest configures it: no sampling parameters, thinking level minimal."""
    info = model_info("gemini", model, thinking_level=GEMINI_THINKING_LEVEL,
                      parameters={"thinking_level": GEMINI_THINKING_LEVEL})
    info["sampling"]["omitted_parameters"] = list(GEMINI_OMITTED)
    return info


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def provider_usage(response, *, failed: bool = False) -> dict:
    """Usage the provider reported (LangChain ``usage_metadata``), never estimated."""
    meta = None if response is None else _get(response, "usage_metadata")
    if not isinstance(meta, dict):
        why = "model call failed" if failed else (
            "no model call was made" if response is None else "provider reported no usage")
        return {k: measured(None, why) for k in ("input_tokens", "output_tokens",
                                                 "reasoning_tokens", "total_tokens")}
    reasoning = (meta.get("output_token_details") or {}).get("reasoning")
    return {
        "input_tokens": measured(meta.get("input_tokens"), "provider did not report input tokens"),
        "output_tokens": measured(meta.get("output_tokens"), "provider did not report output tokens"),
        "reasoning_tokens": measured(
            reasoning, "provider did not report reasoning tokens separately; "
                       "output_tokens is the total and its breakdown is unavailable"),
        "total_tokens": measured(meta.get("total_tokens"), "provider did not report total tokens"),
    }


def truncation(response) -> dict:
    meta = None if response is None else _get(response, "response_metadata")
    reason = None
    if isinstance(meta, dict):
        reason = meta.get("finish_reason") or meta.get("stop_reason")
    if reason is None:
        return {"finish_reason": measured(None, "provider reported no finish reason"),
                "truncated": measured(None, "finish reason unknown")}
    reason = str(getattr(reason, "name", reason))
    return {"finish_reason": measured(reason), "truncated": measured(reason in _TRUNCATED)}


def timed(fn):
    """Run one model call. Returns (response, error, latency_ms); never raises."""
    start = time.perf_counter()
    try:
        response, error = fn(), None
    except Exception as e:  # noqa: BLE001 - the caller decides; the trace records it
        response, error = None, e
    return response, error, round((time.perf_counter() - start) * 1000, 3)


class TraceWriter:
    """Appends one redacted JSONL line per model call to ``path``."""

    def __init__(self, path, *, store_prompt_content: bool = False, commit: dict | None = None):
        self.path = Path(path)
        self.store_prompt_content = store_prompt_content is True
        self.commit = commit if commit is not None else git_commit()
        self._calls: dict[tuple, int] = {}

    def write(self, context: dict, *, call_kind: str, model: dict, messages, segments,
              response=None, error: BaseException | None = None, latency_ms: float | None = None,
              writes: list | None = None, quarantine: list | None = None,
              mode: str | None = None, policy: dict | None = None) -> dict:
        if set(context) != set(CONTEXT_KEYS):
            raise ValueError(f"context needs exactly {CONTEXT_KEYS}")
        if call_kind not in CALL_KINDS:
            raise ValueError(f"call_kind must be one of {CALL_KINDS}")
        if mode is not None and mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        messages = [(role, text) for role, text in messages]
        segments = [_segment(s) for s in segments]
        no_call = call_kind == "no_call"
        turn = tuple(context[k] for k in CONTEXT_KEYS)
        index = self._calls.get(turn, 0) + (0 if no_call else 1)
        self._calls[turn] = index
        record = {
            "schema_version": SCHEMA_VERSION,
            "recorded_at": datetime.now(UTC).isoformat(),
            "mode": mode,
            **context,
            "call_kind": call_kind,
            "call_index": None if no_call else index,
            "status": "failed" if error is not None else "completed",
            "model": model,
            "commit": self.commit,
            "latency_ms": measured(None if no_call else latency_ms,
                                   "no model call was made" if no_call else "latency not measured"),
            "prompt": {"sha256": prompt_hash(messages), "content_stored": self.store_prompt_content,
                       "content": ([list(m) for m in messages] if self.store_prompt_content
                                   else None)},
            "segments": segments,
            "estimated_tokens": {"method": "ceil(chars/4)", "prompt_total":
                                 estimate_tokens("".join(t for _, t in messages))},
            "provider_usage": provider_usage(response, failed=error is not None and not no_call),
            "truncation": truncation(response),
            "writes": measured(writes, "not recorded for this call"),
            "quarantine": measured(quarantine, "not recorded for this call"),
            "policy": policy,  # policy configuration, switches, write and duplicate counts (issue #30)
            "error": None if error is None else {"type": type(error).__name__,
                                                 "message": redact(str(error))},
        }
        record = _redact_all(record)
        if error is not None:
            log.warning("eval model call failed (%s/%s/%s): %s", record["case_id"],
                        record["turn_id"], call_kind, record["error"]["message"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record


def _segment(s: dict) -> dict:
    if s.get("type") not in SEGMENT_TYPES:
        raise ValueError(f"segment type must be one of {SEGMENT_TYPES}")
    out = {"type": s["type"], "estimated_tokens": estimate_tokens(s.get("text", ""))}
    if s["type"] == "memory":
        out["memory_id"] = s.get("memory_id")
        out["memory_source"] = s.get("source")
    return out
