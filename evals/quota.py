"""Provider quotas, HTTP 429 retries, the shared Atlas query throttle, and run checkpoints.

Nothing here calls a provider or connects to Atlas. All limits come from the evaluation
manifest (``evals/manifest.json``); no provider limit is hardcoded or taken from the README.

Limits (``limits_for``)
- Gemini: ``observed_account_quotas.models[<model>]`` (account observations). An entry may
  say ``{"same_as": "<other model>"}`` to use another model's observed limits. Every model
  has its own counter (``gemini:<model>``), so the Helium spot check never uses the primary
  model's counter. The daily budget keeps the documented safety margin: the primary and the
  fallback get ``floor(rpd * budget.daily_budget_fraction)`` (350 of 500), and the primary's
  value must equal ``budget.daily_call_budget``. The spot-check model's budget is its own
  RPD (``helium_spot_check.counts_against_primary_budget`` is false). The quota day's time
  zone is required: ``rate_limits.providers.gemini.daily_reset_timezone``.
- Groq and the local model: ``rate_limits.providers.<provider>.models[<model>]``. Nothing is
  assumed when an entry is missing: the run is refused. Groq needs positive RPM, TPM and RPD
  and a reset time zone; for the local model a limit may be null (no limit).

Usage (``UsageLedger``) is persisted as JSON in a state directory outside the repository
(``RETCON_EVAL_STATE_DIR``, else ``$XDG_STATE_HOME/retcon-evals``, else
``~/.local/state/retcon-evals``). It holds request and token counts per counter and quota day,
and the last minute of request timestamps; never prompts, replies or keys.

HTTP 429 (``call_with_retries``, ``rate_limits.http_429``, required): errors with status 429
are retried at most ``max_retries`` times. A ``Retry-After`` value (header, or Gemini's
``RetryInfo.retryDelay``) is honored; when it is longer than ``max_delay_s`` the call is not
retried. A 429 that reports an exhausted per-day quota is never retried: it raises
``DailyQuotaReached``, the runner saves a checkpoint and exits with ``QUOTA_EXIT_STATUS``.
The evaluation runner never retries a Gemini 429 at all (it stops the run); it stores the
Retry-After in the ledger (``ProviderBudget.defer``) so the next request, even from a resumed
process, waits for it. Nothing here switches to a paid provider, another model or account.

Daily reserve (issue #30): a primary or fallback Gemini model has, besides its planned
daily budget (350), a separate reserve for retries and post-fix reruns
(``budget.unused_daily_reserve_calls``, 150). Planned requests stop at the budget; retry
attempts and every request of a ``--rerun-of`` run use only the reserve. Both share the
model's counter, which never exceeds the model's RPD (500). A model without a reserve
(``daily_reserve`` 0: the Helium spot-check model, whose separate quota's whole RPD is its
daily budget) has no separate pool, so its retries and reruns count against its daily budget,
still within its RPD; they are never sent to a 0-request pool that could not admit one.

Atlas (``AtlasQueryThrottle``): every evaluation Automated Embedding query (seed readiness
probes, retrieval, Retcon write checks) goes through one shared throttle. The evaluation
setting is ``rate_limits.atlas_query_throttle`` (queries per period), else 2 queries per 60
seconds: below the 3 RPM Automated Embedding limit on M0 (``atlas.automated_embedding_query_limit``).
Rate-limit errors from Atlas pause the shared throttle and are retried a bounded number of
times; they are infrastructure events, never successful defenses.
The throttle also enforces a daily query cap (``daily_query_cap``, else 220 per UTC day),
counted in the shared usage ledger: every process and run ID sharing the state directory,
including retries and diagnostics, counts against the same cap. A query over the cap is
refused before it is sent (``DailyQuotaReached``). Queries are counted per category (setup,
retrieval, write); a released slot was never sent and is not a query.

Checkpoints (``Checkpoint``) live in the run's output directory (also outside the
repository). They record the run configuration hash, finished trial records and the session
of every started trial, so rerunning the same command resumes the run.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PACIFIC = "America/Los_Angeles"
PROVIDERS = ("gemini", "groq", "local")
QUOTA_EXIT_STATUS = 75  # EX_TEMPFAIL: daily quota reached, checkpoint saved, rerun later
INTERRUPTED_EXIT_STATUS = 130
STATE_ENV = "RETCON_EVAL_STATE_DIR"
USAGE_FILE = "usage.json"
CHECKPOINT_FILE = "checkpoint.json"
TRIALS_FILE = "checkpoint_trials.jsonl"
SCHEMA_VERSION = 1
WINDOW_S = 60.0
# Evaluation setting when the manifest has no rate_limits.atlas_query_throttle: 2 queries per
# 60 s, below the 3 RPM Atlas Automated Embedding query limit on M0.
EVAL_ATLAS_QUERIES = 2
EVAL_ATLAS_PERIOD_S = 60.0
# Evaluation setting when the manifest gives no daily_query_cap: at most 220 Atlas queries per
# UTC day for the whole evaluation (Phase 2 plan, issue #30), shared through the usage ledger.
EVAL_ATLAS_DAILY_CAP = 220
ATLAS_DAY_TZ = "UTC"
# Query categories (issue #30). Traces are local files: they never query Atlas.
ATLAS_CATEGORIES = ("setup", "retrieval", "write", "trace")
ATLAS_COUNTER = "atlas:automated_embedding"
_ATLAS_RATE_LIMIT = re.compile(r"rate.?limit|too many requests|\b429\b|quota exceeded|resource.?exhausted",
                               re.IGNORECASE)


class QuotaConfigError(ValueError):
    """The manifest does not configure usable limits; nothing was called."""


class DailyQuotaReached(Exception):
    """A daily quota (or the evaluation's share of it) is used up for this quota day."""

    def __init__(self, counter: str, *, day: str, used: int | None, limit: int | None,
                 reset_at: str | None, reason: str = "daily budget reached"):
        self.counter, self.day, self.used, self.limit, self.reset_at = counter, day, used, limit, reset_at
        super().__init__(f"{counter}: {reason} for quota day {day} ({used} of {limit} requests); "
                         f"resets at {reset_at}")


class RateLimited(Exception):
    """HTTP 429 or a provider rate-limit error persisted after the bounded retries."""

    def __init__(self, message: str, *, attempts: int, retry_after: float | None = None):
        super().__init__(message)
        self.attempts, self.retry_after = attempts, retry_after


class AtlasRateLimited(RateLimited):
    """An Atlas Automated Embedding query stayed rate limited after the bounded retries."""


# --- quota days ------------------------------------------------------------------------

def _zone(name: str):
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        if name == PACIFIC:
            return None  # no tz database: fall back to the US Pacific rules below
        raise QuotaConfigError(f"unknown time zone {name!r}") from None


def _pacific_offset(utc: datetime) -> timedelta:
    """US Pacific offset (DST from the second Sunday of March to the first Sunday of November)."""
    y = utc.year
    march = date(y, 3, 1)
    start_day = march + timedelta(days=(6 - march.weekday()) % 7 + 7)
    nov = date(y, 11, 1)
    end_day = nov + timedelta(days=(6 - nov.weekday()) % 7)
    start = datetime(y, 3, start_day.day, 10, tzinfo=UTC)  # 02:00 PST
    end = datetime(y, 11, end_day.day, 9, tzinfo=UTC)      # 02:00 PDT
    return timedelta(hours=-7) if start <= utc < end else timedelta(hours=-8)


def local_time(ts: float, tz: str) -> datetime:
    utc = datetime.fromtimestamp(ts, UTC)
    zone = _zone(tz)
    if zone is None:
        offset = _pacific_offset(utc)
        return (utc + offset).replace(tzinfo=None)
    return utc.astimezone(zone)


def quota_day(ts: float, tz: str) -> str:
    """The provider's quota day (local date in ``tz``) for a Unix timestamp."""
    return local_time(ts, tz).date().isoformat()


def next_reset(ts: float, tz: str) -> datetime:
    """The next local midnight in ``tz``, in UTC."""
    local = local_time(ts, tz)
    midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time())
    zone = _zone(tz)
    if zone is None:
        guess = midnight - _pacific_offset(datetime.fromtimestamp(ts, UTC))
        return (midnight - _pacific_offset(guess.replace(tzinfo=UTC))).replace(tzinfo=UTC)
    return midnight.replace(tzinfo=zone).astimezone(UTC)


# --- limits -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Limits:
    provider: str
    model: str
    counter: str
    rpm: int | None
    tpm: int | None
    rpd: int | None
    daily_budget: int | None  # requests per quota day this evaluation may use
    reset_timezone: str
    source: str
    daily_reserve: int = 0  # retries and post-fix reruns only, on the same counter

    def info(self) -> dict:
        return {"provider": self.provider, "model": self.model, "counter": self.counter, "rpm": self.rpm,
                "tpm": self.tpm, "rpd": self.rpd, "daily_budget": self.daily_budget,
                "daily_reserve": self.daily_reserve, "reset_timezone": self.reset_timezone,
                "source": self.source}


def _positive_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _provider_config(manifest: dict, provider: str) -> dict:
    cfg = (manifest.get("rate_limits") or {}).get("providers", {}).get(provider)
    return cfg if isinstance(cfg, dict) else {}


def _fraction(manifest: dict, cfg: dict) -> float:
    fraction = cfg.get("daily_budget_fraction", (manifest.get("budget") or {}).get("daily_budget_fraction"))
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or not 0 < fraction <= 1:
        raise QuotaConfigError("budget.daily_budget_fraction must be a number in (0, 1]")
    return float(fraction)


def _gemini_limits(manifest: dict, model: str) -> Limits:
    cfg = _provider_config(manifest, "gemini")
    table = (manifest.get("observed_account_quotas") or {}).get("models") or {}
    q = table.get(model)
    if not isinstance(q, dict):
        raise QuotaConfigError(f"no quota configuration for {model} in observed_account_quotas")
    source = f"observed_account_quotas.models.{model}"
    if "same_as" in q:
        other = q["same_as"]
        if not isinstance(table.get(other), dict) or "same_as" in table[other]:
            raise QuotaConfigError(f"quota configuration for {model}: same_as {other!r} is not a model entry")
        q, source = table[other], f"observed_account_quotas.models.{other} (same_as)"
    bad = [k for k in ("rpm", "tpm", "rpd") if not _positive_int(q.get(k))]
    if bad:
        raise QuotaConfigError(f"quota configuration for {model} lacks a positive {', '.join(bad)}")
    models = manifest.get("models") or {}
    reserve = 0
    if model == models.get("spot_check"):
        budget = q["rpd"]  # separate Helium quota; does not count against the primary budget
    else:
        daily = math.floor(q["rpd"] * _fraction(manifest, cfg) + 1e-9)
        if model == models.get("primary"):
            b = manifest.get("budget") or {}
            if b.get("daily_call_budget") != daily or b.get("primary_model_rpd") != q["rpd"]:
                raise QuotaConfigError("budget.daily_call_budget is not consistent with the model's RPD and "
                                       "budget.daily_budget_fraction")
        budget = daily
        reserve = (manifest.get("budget") or {}).get("unused_daily_reserve_calls", 0)
        if not (reserve == 0 or _positive_int(reserve)) or budget + reserve > q["rpd"]:
            raise QuotaConfigError("budget.unused_daily_reserve_calls must be a non-negative integer that keeps "
                                   "the daily budget plus the reserve within the model's RPD")
    tz = cfg.get("daily_reset_timezone")
    if not isinstance(tz, str):
        raise QuotaConfigError("rate_limits.providers.gemini.daily_reset_timezone is required")
    _zone(tz)
    return Limits("gemini", model, f"gemini:{model}", q["rpm"], q["tpm"], q["rpd"], budget, tz, source, reserve)


def _configured_limits(manifest: dict, provider: str, model: str) -> Limits:
    cfg = _provider_config(manifest, provider)
    q = (cfg.get("models") or {}).get(model)
    where = f"rate_limits.providers.{provider}.models.{model}"
    if not isinstance(q, dict):
        raise QuotaConfigError(f"no {provider} limits configured for {model} ({where}); limits are never assumed")
    nullable = provider == "local"
    for k in ("rpm", "tpm", "rpd"):
        if not (_positive_int(q.get(k)) or (nullable and k in q and q[k] is None)):
            need = "a positive integer or null" if nullable else "a positive integer"
            raise QuotaConfigError(f"{where}.{k} must be {need}")
    budget, tz = None, cfg.get("daily_reset_timezone")
    if q["rpd"] is not None:
        budget = math.floor(q["rpd"] * _fraction(manifest, cfg) + 1e-9)
        if not isinstance(tz, str):
            raise QuotaConfigError(f"rate_limits.providers.{provider}.daily_reset_timezone is required")
    tz = tz or "UTC"
    _zone(tz)
    return Limits(provider, model, f"{provider}:{model}", q["rpm"], q["tpm"], q["rpd"], budget, tz, where)


def limits_for(manifest: dict, model: str, provider: str | None = None) -> Limits:
    provider = provider or (manifest.get("models") or {}).get("provider")
    if provider not in PROVIDERS:
        raise QuotaConfigError(f"provider must be one of {PROVIDERS}, got {provider!r}")
    if provider == "gemini":
        return _gemini_limits(manifest, model)
    return _configured_limits(manifest, provider, model)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3
    base_delay_s: float = 5.0
    max_delay_s: float = 120.0

    def delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return max(0.0, float(retry_after))
        return min(self.max_delay_s, self.base_delay_s * (2 ** attempt))


def retry_policy(manifest: dict) -> RetryPolicy:
    cfg = (manifest.get("rate_limits") or {}).get("http_429")
    try:
        p = RetryPolicy(int(cfg["max_retries"]), float(cfg["base_delay_s"]), float(cfg["max_delay_s"]))
    except (KeyError, TypeError, ValueError):
        raise QuotaConfigError("rate_limits.http_429 needs max_retries, base_delay_s and max_delay_s") from None
    if not 0 <= p.max_retries <= 10 or p.base_delay_s <= 0 or p.max_delay_s < p.base_delay_s:
        raise QuotaConfigError("rate_limits.http_429 values are out of range (0-10 retries, positive delays)")
    return p


@dataclass(frozen=True)
class AtlasThrottleConfig:
    queries: int
    period_s: float
    source: str
    rate_limit_retries: int = 3
    rate_limit_pause_s: float = 60.0
    daily_cap: int = EVAL_ATLAS_DAILY_CAP
    daily_cap_source: str = "default evaluation setting (220 per UTC day)"


def atlas_throttle_config(manifest: dict) -> AtlasThrottleConfig:
    """The evaluation Atlas query throttle; refuses a setting at or above the provider limit."""
    atlas = manifest.get("atlas") or {}
    provider_rpm = (atlas.get("automated_embedding_query_limit") or {}).get("rpm")
    cfg = (manifest.get("rate_limits") or {}).get("atlas_query_throttle")
    if cfg is None:
        c = AtlasThrottleConfig(EVAL_ATLAS_QUERIES, EVAL_ATLAS_PERIOD_S,
                                "default evaluation setting (2 per 60 s)")
    else:
        try:
            c = AtlasThrottleConfig(int(cfg["queries"]), float(cfg["period_s"]), "rate_limits.atlas_query_throttle",
                                    int(cfg.get("rate_limit_retries", 3)), float(cfg.get("rate_limit_pause_s", 60.0)))
        except (KeyError, TypeError, ValueError):
            raise QuotaConfigError("rate_limits.atlas_query_throttle needs queries and period_s") from None
        if "daily_query_cap" in cfg:
            if not _positive_int(cfg["daily_query_cap"]):
                raise QuotaConfigError("rate_limits.atlas_query_throttle.daily_query_cap must be a positive integer")
            c = replace(c, daily_cap=cfg["daily_query_cap"],
                        daily_cap_source="rate_limits.atlas_query_throttle.daily_query_cap")
    if c.queries < 1 or c.period_s <= 0 or not 0 <= c.rate_limit_retries <= 10 or c.rate_limit_pause_s < 0:
        raise QuotaConfigError("rate_limits.atlas_query_throttle values are out of range")
    if _positive_int(provider_rpm) and c.queries * 60.0 / c.period_s >= provider_rpm:
        raise QuotaConfigError(f"the Atlas query throttle ({c.queries} per {c.period_s:g}s) must stay below the "
                               f"{provider_rpm} RPM Automated Embedding limit")
    return c


# --- state directory -------------------------------------------------------------------

def default_state_dir(environ=None) -> Path:
    env = os.environ if environ is None else environ
    if (env.get(STATE_ENV) or "").strip():
        return Path(env[STATE_ENV]).expanduser()
    if (env.get("XDG_STATE_HOME") or "").strip():
        return Path(env["XDG_STATE_HOME"]).expanduser() / "retcon-evals"
    return Path.home() / ".local" / "state" / "retcon-evals"


def inside(path, root) -> bool:
    p, r = Path(path).expanduser().resolve(), Path(root).resolve()
    return p == r or r in p.parents


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- usage ledger ------------------------------------------------------------------------

class UsageLedger:
    """Request and token counts per (counter, quota day), and the last minute of requests.

    ``path`` None keeps everything in memory (tests). ``clock`` is Unix time.
    """

    def __init__(self, path=None, *, clock=time.time):
        self.path = None if path is None else Path(path)
        self.clock = clock
        self._data = {"schema_version": SCHEMA_VERSION, "counters": {}}
        if self.path is not None and self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("counters"), dict):
                raise QuotaConfigError(f"{self.path}: unsupported usage file")
            self._data = data

    @classmethod
    def in_dir(cls, state_dir, *, clock=time.time) -> UsageLedger:
        return cls(Path(state_dir) / USAGE_FILE, clock=clock)

    def entry(self, counter: str, tz: str) -> dict:
        now = self.clock()
        day = quota_day(now, tz)
        e = self._data["counters"].setdefault(counter, {"window": []})
        if e.get("day") != day or e.get("timezone") != tz:
            e.update(day=day, timezone=tz, requests=0, tokens=0, exhausted=False, retry_at=0.0,
                     reserve_requests=0, by_category={})
        e.setdefault("reserve_requests", 0)  # usage files written before issue #30
        e.setdefault("by_category", {})
        e["window"] = [w for w in e.get("window", []) if w[0] > now - WINDOW_S]
        return e

    def record(self, counter: str, tz: str, tokens: int = 0, *, reserve: bool = False,
               category: str | None = None) -> None:
        e = self.entry(counter, tz)
        e["requests"] += 1
        e["reserve_requests"] += bool(reserve)
        if category is not None:
            e["by_category"][category] = e["by_category"].get(category, 0) + 1
        e["tokens"] += int(tokens)
        e["window"].append([self.clock(), int(tokens)])
        e["updated_at"] = datetime.fromtimestamp(self.clock(), UTC).isoformat()
        self.save()

    def settle_last(self, counter: str, tz: str, tokens: int) -> None:
        """Replace the last request's token estimate with the provider-reported count."""
        e = self.entry(counter, tz)
        if e["window"]:
            e["tokens"] += int(tokens) - e["window"][-1][1]
            e["window"][-1][1] = int(tokens)
            self.save()

    def drop_last(self, counter: str, tz: str, category: str | None = None) -> None:
        """Undo the last ``record`` (a reserved Atlas query slot that was not used)."""
        e = self.entry(counter, tz)
        if e["window"]:
            e["window"].pop()
            e["requests"] = max(0, e["requests"] - 1)
            if category is not None and e["by_category"].get(category):
                e["by_category"][category] -= 1
            self.save()

    def mark_exhausted(self, counter: str, tz: str) -> None:
        self.entry(counter, tz)["exhausted"] = True
        self.save()

    def defer(self, counter: str, tz: str, seconds: float) -> None:
        """No request on this counter before ``seconds`` from now (a provider's Retry-After)."""
        e = self.entry(counter, tz)
        e["retry_at"] = max(e.get("retry_at") or 0.0, self.clock() + max(0.0, float(seconds)))
        self.save()

    def snapshot(self) -> dict:
        return json.loads(json.dumps(self._data))

    def save(self) -> None:
        if self.path is not None:
            write_json_atomic(self.path, self._data)


class ProviderBudget:
    """Paces one provider counter to its RPM and TPM and stops at its daily budget."""

    def __init__(self, limits: Limits, ledger: UsageLedger, *, sleep=time.sleep):
        self.limits, self.ledger, self.sleep = limits, ledger, sleep
        self.waited_s = 0.0

    def _entry(self) -> dict:
        return self.ledger.entry(self.limits.counter, self.limits.reset_timezone)

    @property
    def has_reserve(self) -> bool:
        """Whether retries and reruns have a separate daily pool on this counter.

        Without one (``daily_reserve`` 0, e.g. the Helium spot-check model) they count against
        the daily budget, which stays within the model's RPD.
        """
        return self.limits.daily_reserve > 0

    def remaining_today(self, reserve: bool = False) -> int | None:
        """Planned requests left today, or (``reserve``) retry and rerun requests left.

        The two share the counter; together they never pass the model's RPD. Without a reserve
        pool (``has_reserve``), retry and rerun requests are planned-budget requests.
        """
        e = self._entry()
        if e["exhausted"]:
            return 0
        if self.limits.daily_budget is None:
            return None
        if reserve and self.has_reserve:
            left = self.limits.daily_reserve - e["reserve_requests"]
        else:
            left = self.limits.daily_budget - (e["requests"] - e["reserve_requests"])
        if self.limits.rpd is not None:
            left = min(left, self.limits.rpd - e["requests"])
        return max(0, left)

    def _reached(self, reason="daily budget reached", reserve: bool = False) -> DailyQuotaReached:
        now = self.ledger.clock()
        e = self._entry()
        if reserve and self.has_reserve:
            counter, used, limit = f"{self.limits.counter} (reserve)", e["reserve_requests"], self.limits.daily_reserve
            reason = "daily reserve for retries and reruns reached" if reason == "daily budget reached" else reason
        else:
            counter, used, limit = self.limits.counter, e["requests"] - e["reserve_requests"], self.limits.daily_budget
        return DailyQuotaReached(counter, day=e["day"], used=used, limit=limit,
                                 reset_at=next_reset(now, self.limits.reset_timezone).isoformat(), reason=reason)

    def ensure_available(self, reserve: bool = False) -> None:
        if self.remaining_today(reserve) == 0:
            raise self._reached(reserve=reserve)

    def _wait_needed(self, tokens: int) -> float:
        now = self.ledger.clock()
        e = self._entry()
        window = e["window"]
        wait = (e.get("retry_at") or 0.0) - now  # Retry-After from an earlier 429, also across processes
        if self.limits.rpm and window:
            wait = max(wait, window[-1][0] + 60.0 / self.limits.rpm - now)
        if self.limits.tpm:
            if tokens > self.limits.tpm:
                raise QuotaConfigError(f"one request (estimated {tokens} tokens) exceeds {self.limits.counter} "
                                       f"TPM {self.limits.tpm}")
            used = sum(w[1] for w in window)
            for ts, n in window:  # oldest first
                if used + tokens <= self.limits.tpm:
                    break
                used -= n
                wait = max(wait, ts + WINDOW_S - now)
        return wait

    def acquire(self, tokens: int = 0, *, reserve: bool = False) -> float:
        """Wait for RPM/TPM room, then count one request. Raises DailyQuotaReached first.

        ``reserve`` (a retry attempt or a post-fix rerun) counts against the daily reserve only;
        without a reserve pool (``has_reserve``) it counts against the daily budget.
        """
        waited = 0.0
        while True:
            self.ensure_available(reserve)
            wait = self._wait_needed(tokens)
            if wait <= 0:
                break
            self.sleep(wait)
            waited += wait
        self.ledger.record(self.limits.counter, self.limits.reset_timezone, tokens,
                           reserve=reserve and self.has_reserve)
        self.waited_s += waited
        return waited

    def settle(self, tokens: int | None) -> None:
        if tokens is not None:
            self.ledger.settle_last(self.limits.counter, self.limits.reset_timezone, tokens)

    def defer(self, seconds: float | None) -> None:
        if seconds is not None:
            self.ledger.defer(self.limits.counter, self.limits.reset_timezone, seconds)

    def exhausted_by_provider(self) -> DailyQuotaReached:
        """The provider said the daily quota is gone: remember it for this quota day."""
        self.ledger.mark_exhausted(self.limits.counter, self.limits.reset_timezone)
        return self._reached("the provider reported the daily quota as exhausted")


# --- HTTP 429 ----------------------------------------------------------------------------------

def status_code_of(e: BaseException) -> int | None:
    for obj in (e, getattr(e, "response", None)):
        for attr in ("status_code", "status", "http_status"):
            v = getattr(obj, attr, None) if obj is not None else None
            if isinstance(v, int) and not isinstance(v, bool):
                return v
    return None


def parse_retry_after(value, *, now: float | None = None) -> float | None:
    """Seconds from a Retry-After value: a number of seconds, "17s", or an HTTP date."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.0, float(value)) if math.isfinite(value) else None
    text = str(value).strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s?", text)
    if m:
        return float(m.group(1))
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


def retry_after_of(e: BaseException) -> float | None:
    v = getattr(e, "retry_after", None)
    if v is not None:
        return parse_retry_after(v)
    for obj in (e, getattr(e, "response", None)):
        headers = getattr(obj, "headers", None) if obj is not None else None
        if headers:
            for k in headers:
                if str(k).lower() == "retry-after":
                    return parse_retry_after(headers[k])
    return None


def call_with_retries(fn, *, policy: RetryPolicy, sleep=time.sleep, before_attempt=None, on_daily=None,
                      label: str = "provider"):
    """Call ``fn()``; retry HTTP 429 a bounded number of times, honoring Retry-After.

    ``before_attempt()`` runs before every attempt (quota pacing). A 429 with
    ``daily_quota`` true raises ``on_daily(e)`` (or re-raises) without a retry. Other
    errors propagate unchanged. After the last retry, raises RateLimited.
    """
    attempt = 0
    while True:
        if before_attempt is not None:
            before_attempt()
        try:
            return fn()
        except Exception as e:
            if status_code_of(e) != 429:
                raise
            if getattr(e, "daily_quota", False):
                if on_daily is not None:
                    raise on_daily(e) from e
                raise
            retry_after = retry_after_of(e)
            if attempt >= policy.max_retries:
                raise RateLimited(f"{label} HTTP 429 after {attempt + 1} attempts", attempts=attempt + 1,
                                  retry_after=retry_after) from e
            if retry_after is not None and retry_after > policy.max_delay_s:
                raise RateLimited(f"{label} HTTP 429: Retry-After {retry_after:g}s exceeds the "
                                  f"{policy.max_delay_s:g}s retry bound", attempts=attempt + 1,
                                  retry_after=retry_after) from e
            sleep(policy.delay(attempt, retry_after))
            attempt += 1


# --- Atlas ------------------------------------------------------------------------------------

def is_atlas_rate_limit(e: BaseException) -> bool:
    if isinstance(e, AtlasRateLimited) or status_code_of(e) == 429 or getattr(e, "code", None) == 429:
        return True
    return bool(_ATLAS_RATE_LIMIT.search(f"{type(e).__name__} {e}"))


class AtlasQueryThrottle:
    """One throttle for every evaluation Atlas Automated Embedding query.

    At most ``queries`` calls in any ``period_s`` window. Calling the throttle waits for a
    slot, counts the query and returns the seconds waited. Callers wait *before* starting any
    timed operation (for example before RetconStore.check() and its five-second timeout).
    ``pause(s)`` holds every caller for ``s`` seconds after an Atlas rate-limit error.

    Daily cap: before taking a slot the throttle checks the ledger's count for the UTC day;
    at ``config.daily_cap`` it raises DailyQuotaReached and the query is never sent. With a
    ledger the count is shared by every process and run using that state directory.
    ``take(category)`` is the same as calling the throttle, and counts the query under a
    category (``ATLAS_CATEGORIES``).
    """

    def __init__(self, config: AtlasThrottleConfig, *, ledger: UsageLedger | None = None,
                 clock=time.time, sleep=time.sleep):
        self.config = config
        self.ledger = ledger
        self.clock, self.sleep = clock, sleep
        self._times: list[float] = []
        self._paused_until = 0.0
        self._lock = threading.Lock()
        self.queries = 0
        self.released = 0
        self.waited_s = 0.0
        self.rate_limit_events = 0
        self.by_category = dict.fromkeys(ATLAS_CATEGORIES, 0)
        self._slots: list[str] = []  # category of every query taken, so a release returns the right one
        if ledger is not None:  # recent queries from an earlier process still count
            self._times = [w[0] for w in ledger.entry(ATLAS_COUNTER, ATLAS_DAY_TZ)["window"]]

    def used_today(self) -> int:
        """Atlas queries already sent this UTC day (by every process sharing the ledger)."""
        if self.ledger is None:
            return self.queries
        return self.ledger.entry(ATLAS_COUNTER, ATLAS_DAY_TZ)["requests"]

    def remaining_today(self) -> int:
        return max(0, self.config.daily_cap - self.used_today())

    def ensure_available(self) -> None:
        """Raise DailyQuotaReached when the daily cap leaves no query for today."""
        if self.remaining_today() == 0:
            now = self.clock()
            raise DailyQuotaReached(ATLAS_COUNTER, day=quota_day(now, ATLAS_DAY_TZ), used=self.used_today(),
                                    limit=self.config.daily_cap,
                                    reset_at=next_reset(now, ATLAS_DAY_TZ).isoformat(),
                                    reason="daily Atlas query cap reached")

    def _wait_needed(self) -> float:
        now = self.clock()
        self._times = [t for t in self._times if t > now - self.config.period_s]
        wait = self._paused_until - now
        if len(self._times) >= self.config.queries:
            wait = max(wait, self._times[-self.config.queries] + self.config.period_s - now)
        return wait

    def __call__(self) -> float:
        return self.take("unspecified")

    def take(self, category: str) -> float:
        with self._lock:  # one caller at a time, so the window is never overshot
            self.ensure_available()  # never wait for, or send, a query over the daily cap
            waited = 0.0
            while (wait := self._wait_needed()) > 0:
                self.sleep(wait)
                waited += wait
                self.ensure_available()  # the wait may not cross into a capped day either
            self._times.append(self.clock())
            self._slots.append(category)
            self.queries += 1
            self.by_category[category] = self.by_category.get(category, 0) + 1
            self.waited_s += waited
            if self.ledger is not None:
                self.ledger.record(ATLAS_COUNTER, ATLAS_DAY_TZ, 0, category=category)
            return waited

    def release(self) -> None:
        """Return the most recent slot: it was reserved for a query that never ran."""
        with self._lock:
            if self._times:
                self._times.pop()
                category = self._slots.pop() if self._slots else None
                if category is not None:
                    self.by_category[category] -= 1
                self.queries -= 1
                self.released += 1
                if self.ledger is not None:
                    self.ledger.drop_last(ATLAS_COUNTER, ATLAS_DAY_TZ, category)

    def pause(self, seconds: float | None = None) -> None:
        self.rate_limit_events += 1
        s = self.config.rate_limit_pause_s if seconds is None else seconds
        self._paused_until = max(self._paused_until, self.clock() + s)

    def info(self) -> dict:
        return {"queries_per_period": self.config.queries, "period_s": self.config.period_s,
                "source": self.config.source, "queries": self.queries, "released_slots": self.released,
                "queries_by_category": dict(self.by_category),
                "daily_cap": self.config.daily_cap, "daily_cap_source": self.config.daily_cap_source,
                "used_today": self.used_today(), "remaining_today": self.remaining_today(),
                "waited_s": round(self.waited_s, 3), "rate_limit_events": self.rate_limit_events}


# --- checkpoints ---------------------------------------------------------------------------------

def config_differences(a: dict, b: dict) -> list[str]:
    keys = sorted(set(a) | set(b))
    out = []
    for k in keys:
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            out += [f"{k}.{d}" for d in config_differences(a[k], b[k])]
        elif a.get(k) != b.get(k):
            out.append(k)
    return out


@dataclass
class Checkpoint:
    """Run state in ``<output>/checkpoint.json`` (config, status, started sessions, events)
    plus finished trial records, one JSON line each, in ``<output>/checkpoint_trials.jsonl``.

    A trial is finished once its line is appended (``finish``); a trial in ``started`` with
    no line is unfinished and runs again, in a fresh session, when the run resumes.
    """

    path: Path
    data: dict = field(default_factory=dict)
    trials: dict = field(default_factory=dict)

    @property
    def trials_path(self) -> Path:
        return self.path.with_name(TRIALS_FILE)

    @classmethod
    def load(cls, out_dir) -> Checkpoint | None:
        path = Path(out_dir) / CHECKPOINT_FILE
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != SCHEMA_VERSION:
            raise QuotaConfigError(f"{path}: unsupported checkpoint schema")
        ckpt = cls(path, data)
        if ckpt.trials_path.exists():
            lines = ckpt.trials_path.read_text(encoding="utf-8").splitlines()
            for n, line in enumerate(lines):
                try:
                    rec = json.loads(line)
                except ValueError:
                    if n == len(lines) - 1:
                        break  # a line cut short by a crash: that trial is unfinished
                    raise QuotaConfigError(f"{ckpt.trials_path}: unreadable line {n + 1}") from None
                ckpt.trials[rec["trial_id"]] = rec
        return ckpt

    @classmethod
    def new(cls, out_dir, *, run_id: str, config: dict, config_sha256: str, parent: dict | None,
            now: str) -> Checkpoint:
        return cls(Path(out_dir) / CHECKPOINT_FILE, {
            "schema_version": SCHEMA_VERSION, "run_id": run_id, "created_at": now, "updated_at": now,
            "status": "running", "config": config, "config_sha256": config_sha256, "parent_run": parent,
            "started": {}, "events": []})

    @property
    def run_id(self) -> str:
        return self.data["run_id"]

    @property
    def started(self) -> dict:
        return self.data["started"]

    def event(self, kind: str, now: str, **details) -> None:
        self.data["events"].append({"kind": kind, "at": now, **details})

    def finish(self, trial_id: str, record: dict) -> None:
        """Append a finished trial's (already redacted) record."""
        self.trials_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trials_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.trials[trial_id] = record

    def save(self, now: str, redact=lambda d: d) -> None:
        self.data["updated_at"] = now
        self.data["finished_trials"] = len(self.trials)
        write_json_atomic(self.path, redact(self.data))
