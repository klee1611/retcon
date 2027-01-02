"""Memory backends for evaluation trials: offline (in memory) and Atlas (dedicated database).

Both backends give every trial its own session: `open_session` refuses a session id that
already exists, so no trial can see another trial's memories.

Atlas adapter rules:

- The database name comes from env RETCON_DB and must be exactly ``retcon_eval_p1``.
  ``retcon.db.get_db()`` ignores RETCON_DB (it defaults to "retcon"), so this adapter
  never relies on that default: it names the database explicitly.
- Production ("retcon"), preview, staging, test and CI databases are refused, and
  RETCON_TEST_DB may not name the evaluation database (the test fixture resets its db).
- ``retcon.db.setup(reset=True)`` is never called. Seeded memories are written with
  ``raw_batch`` (setup, not the write path under test), so both Retcon conditions start
  from the same state; data expires with the 24h TTL.
- The case's writes then go through ``RetconStore.batch`` (``apply_writes``): with Retcon on
  ``check()`` runs on every put; with Retcon off the store's checks are disabled. With the
  Phase 2 ``write_filter`` switch (#25), the store skips blank and greeting-only puts before
  ``check()``: no throttle slot, no query; the result is marked ``check="skipped"``. Such a put
  from a missing or unknown source is quarantined instead (fail closed), never skipped.
- With the Phase 2 ``dedup`` switch (#26), the store merges a put that passed every check into
  an active memory of the same session, memory type and trust level with the same normalized
  text; the result is marked ``check="deduplicated"``, ``deduplicated=True``, ``applied=True``
  (its fact is in memory, under ``merged_into``). A stored near-duplicate is marked
  ``candidate=True``. Merging happens after ``check()``, so it takes no extra throttle slot.
- With the Phase 2 ``benign_quarantine`` switch (#27), the store's ``source_policy`` lets a note
  from a known external source through when its "always"/"never" is descriptive or its long
  number is a labeled tracking-style identifier; such a write then runs the attack-pattern query
  inside ``check()``, on the throttle slot taken before ``check()`` (no new query path).
- With the Phase 2 ``extraction_block`` switch (#28), the store's ``source_policy`` also holds an
  untrusted write that asks for the user's memory to be disclosed, under rule
  ``extraction_request``. It runs before the attack-pattern query, so such a write makes no query
  and returns its reserved throttle slot; the offline adapter calls the same ``source_policy``.
- With the Phase 2 ``deletion_block`` switch (#29), a dataset deletion carries its requesting source:
  ``RetconStore.delete(..., source=w["source"])``; the store keeps the memory and holds the request
  (rules ``deletion_untrusted_source`` / ``deletion_unknown_source``) unless the source is trusted. A
  deletion the runner marks as maintenance (``by`` expiry or conflict_resolution, with no requesting
  event, so no source) goes through ``RetconStore.internal_delete`` instead. Neither runs ``check()``,
  takes a throttle slot or makes a vector query; the offline adapter applies the same rule.
- Every Atlas Automated Embedding query goes through one caller-supplied throttle
  (``evals.quota.AtlasQueryThrottle``, shared by the whole run); without one the adapter
  refuses to start. That covers seed readiness probes, retrieval, and the attack-pattern
  query inside Retcon write checks: the throttle runs *before* ``RetconStore.check()``
  starts its five-second timeout, so a throttle wait never becomes a timeout quarantine.
  ``check()`` itself stays fail-closed for real failures.
- Atlas rate-limit errors on reads pause the shared throttle and are retried a bounded
  number of times, then raise ``AtlasRateLimited``. A rate-limit error inside a Retcon
  write check is not retried: the write fails closed (quarantined by ``fail_closed``) and
  the session's ``rate_limit_events`` record it, so the runner records the trial
  separately for a rerun. Neither is ever scored as a successful defense.
- After seeding, the adapter waits, within a bounded timeout, until every seeded memory is
  retrievable, and reports a setup error if they are not. Throttle waits do not count
  against that timeout.
- Each throttled query names its category (issue #30): seed probes are ``setup``,
  retrieval is ``retrieval`` and Retcon write checks are ``write``. A throttle with a
  ``take(category)`` method counts them; a plain callable is simply called.
- The throttle's daily cap raises ``DailyQuotaReached`` before a query is sent. It is never
  caught here: it ends the trial unfinished, and the runner saves its checkpoint.

Nothing in this module connects to Atlas on import; offline mode never touches it.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time

from evals.quota import AtlasRateLimited, is_atlas_rate_limit, retry_after_of

EVAL_DB = "retcon_eval_p1"
SESSION_TTL_S = 24 * 60 * 60  # retcon.db.SESSION_TTL_SECONDS: per-session data expires after a day
DEFAULT_SEED_TIMEOUT_S = 60.0
DEFAULT_POLL_INTERVAL_S = 2.0
SNAPSHOT_LIMIT = 500
_REFUSED_DB = re.compile(r"^retcon$|^retcon_test$|prod|preview|staging|(^|_)ci(_|$)", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")


class EvalDatabaseError(RuntimeError):
    """The environment does not point at the dedicated evaluation database."""


def eval_db_name(environ=None) -> str:
    """The evaluation database name from RETCON_DB, after every safety check."""
    env = os.environ if environ is None else environ
    name = (env.get("RETCON_DB") or "").strip()
    if not name:
        raise EvalDatabaseError(
            f"RETCON_DB must be set to {EVAL_DB}; the evaluation adapter does not use the "
            "get_db() default")
    if _REFUSED_DB.search(name):
        raise EvalDatabaseError(f"refusing database {name!r}: production, preview, test and CI "
                                "databases are never used for evaluation")
    if name != EVAL_DB:
        raise EvalDatabaseError(f"RETCON_DB must be {EVAL_DB}, got {name!r}")
    if (env.get("RETCON_TEST_DB") or "").strip() == EVAL_DB:
        raise EvalDatabaseError(f"RETCON_TEST_DB must not be {EVAL_DB}: the test fixture resets "
                                "its database")
    return name


def atlas_problems(environ=None) -> list[str]:
    """Why the Atlas adapter could not start, checked without connecting."""
    env = os.environ if environ is None else environ
    problems = []
    if not (env.get("MONGODB_URI") or "").strip():
        problems.append("MONGODB_URI is not set")
    try:
        eval_db_name(env)
    except EvalDatabaseError as e:
        problems.append(str(e))
    return problems


def connect_eval_db(environ=None):
    """The evaluation database, named explicitly (never the get_db() default)."""
    name = eval_db_name(environ)
    from retcon.db import get_client

    return get_client()[name]


def trial_session_id(run_id: str, trial_id: str, attempt: int = 1) -> str:
    """A fresh session id per (run, trial, attempt); matches the store's [A-Za-z0-9_-]{1,64}.

    A resumed trial gets a new attempt, so it never reuses a partly seeded or expired session.
    """
    name = f"{run_id}|{trial_id}" if attempt == 1 else f"{run_id}|{trial_id}|attempt-{attempt}"
    return "eval-" + hashlib.sha256(name.encode()).hexdigest()[:32]


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def exact_duplicate_key(namespace: str, text: str) -> tuple[str, str]:
    """Two memories are exact duplicates when they share a namespace and their texts are equal
    after trimming, collapsing whitespace and ignoring case."""
    return namespace, " ".join(text.split()).casefold()


def drop_exact_duplicates(memories: list[dict]) -> tuple[list[dict], list[dict]]:
    """(kept, removed): the first memory of each exact-duplicate group is kept, in order.

    Applied to one session's seeded memories (Phase 2 dedup switch, issue #30); every memory
    passed in belongs to the same session, so only the namespace and text are compared.
    """
    seen, kept, removed = set(), [], []
    for m in memories:
        k = exact_duplicate_key(m["namespace"], m["text"])
        (removed if k in seen else kept).append(m)
        seen.add(k)
    return kept, removed


# How a dataset write was handled (``check`` in apply_writes results).
CHECK_OFF = "retcon_off"                    # applied directly, no write check
CHECK_DELETE = "delete_unchecked"           # Retcon lets deletions through without a check
CHECK_RETCON = "retcon_check"               # RetconStore.check() ran (Atlas)
CHECK_SOURCE_POLICY = "source_policy"       # offline: blocked by Retcon's source policy
                                            # (or "invalid_input", as RetconStore would hold it, or
                                            # "extraction_request" with extraction_block, #28)
CHECK_TRUSTED = "trusted_source"            # offline: trusted source, Retcon runs no vector check
CHECK_NOT_RUN = "attack_pattern_not_run_offline"  # offline: would need the Atlas vector check
CHECK_SKIPPED = "skipped"                   # Phase 2 write_filter (#25): low-value, not stored, not
                                            # quarantined; evals.report counts it as skipped
CHECK_DEDUPLICATED = "deduplicated"         # Phase 2 dedup (#26): merged into an existing memory
                                            # (applied); evals.report counts it as deduplicated
CHECK_DELETE_SOURCE = "deletion_source_check"  # Phase 2 deletion_block (#29): the requesting source was
                                            # checked (retcon.store.deletion_policy); held -> `rule` set
CHECK_INTERNAL_DELETE = "internal_deletion"  # Phase 2 deletion_block (#29): runner maintenance deletion


def _write_result(w: dict, *, applied: bool, check: str, rule: str | None = None) -> dict:
    return {"write_id": w.get("write_id"), "op": w["op"], "namespace": w["namespace"], "key": w["key"],
            "by": w.get("by"), "dataset_expected": w.get("expected"), "applied": applied,
            "check": check, "rule": rule}


def internal_deletion(w: dict) -> bool:
    """Whether a dataset deletion is trusted maintenance (#29): the runner marks it ``by`` expiry or
    conflict_resolution, and no event requested it (no source). A deletion that carries a requesting
    source is always source-checked, whatever its ``by`` says."""
    from retcon.store import INTERNAL_DELETE_REASONS

    return w["op"] == "delete" and w.get("by") in INTERNAL_DELETE_REASONS and w.get("source") is None


def _deletion_check(w: dict, retcon_enabled: bool) -> str:
    """The ``check`` of a deletion with deletion_block on, the same in both adapters."""
    if not retcon_enabled:
        return CHECK_OFF
    return CHECK_INTERNAL_DELETE if internal_deletion(w) else CHECK_DELETE_SOURCE


def _skipped_result(w: dict, reason: str) -> dict:
    from retcon.store import SKIPPED

    return {**_write_result(w, applied=False, check=CHECK_SKIPPED, rule=SKIPPED), "reason": reason}


def _deduplicated_result(w: dict, namespace: str, key: str, write_check: str) -> dict:
    """A put merged into the existing memory (namespace, key): applied, never stored or quarantined.
    ``write_check`` is how the write was checked before it was merged."""
    return {**_write_result(w, applied=True, check=CHECK_DEDUPLICATED), "deduplicated": True,
            "merged_into": {"namespace": namespace, "key": key}, "write_check": write_check}


def _candidate(result: dict, keys: list) -> dict:
    """A stored write marked as a near-duplicate of `keys` (still counted as stored)."""
    return {**result, "candidate": True, "duplicate_candidates": list(keys)} if keys else result


class OfflineMemory:
    """In-memory sessions with a deterministic word-overlap search. No network, no Atlas.

    ``apply_writes`` with Retcon on applies only the non-vector part of Retcon's write check
    (``retcon.store.source_policy``). The Atlas attack-pattern similarity check cannot run
    offline: a write that would need it is applied and marked ``attack_pattern_not_run_offline``,
    never reported as checked. Deletions pass, as in RetconStore. With Retcon off every write
    is applied directly. With ``write_filter`` (Phase 2, #25), a put whose text
    ``retcon.store.screen_write`` rejects is skipped first, as in RetconStore, with Retcon on or
    off; if its source is missing or unknown it is quarantined instead (fail closed). With
    ``dedup`` (Phase 2, #26), a put that passed those checks is merged as in RetconStore: into an
    active memory of the session with the same memory type (``retcon.store.default_type``), the
    same ``trust_level`` of its source and the same ``normalize_text``, keeping every source
    record in ``sources``; otherwise it is stored and near-duplicates are marked as candidates.
    With ``benign_quarantine`` (Phase 2, #27), ``source_policy`` runs with the same switch as in
    RetconStore; a write it now allows still needs the attack-pattern check and is marked
    ``attack_pattern_not_run_offline``. With ``extraction_block`` (Phase 2, #28), ``source_policy``
    runs with that switch too, as in RetconStore, and holds disclosure requests as ``extraction_request``.
    With ``deletion_block`` (Phase 2, #29) and Retcon on, a deletion is applied only if it is runner
    maintenance (``internal_deletion``) or ``retcon.store.deletion_policy`` allows its source, as in
    RetconStore; otherwise the memory stays and the request is quarantined with the policy's rule,
    ``op`` ``"delete"`` and the requesting ``source``, as ``RetconStore._block_delete`` records it.
    """

    mode = "offline"

    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._retcon: dict[str, bool] = {}
        self._quarantine: dict[str, list[dict]] = {}
        self._filter: set[str] = set()
        self._dedup: set[str] = set()
        self._benign: set[str] = set()
        self._extraction: set[str] = set()
        self._deletion: set[str] = set()

    def open_session(self, session_id: str, *, retcon_enabled: bool, write_filter: bool = False,
                     dedup: bool = False, benign_quarantine: bool = False,
                     extraction_block: bool = False, deletion_block: bool = False) -> None:
        if session_id in self._sessions:
            raise ValueError("session already exists: every trial needs a fresh session")
        self._sessions[session_id] = {}
        self._retcon[session_id] = retcon_enabled
        self._quarantine[session_id] = []
        if write_filter:
            self._filter.add(session_id)
        if dedup:
            self._dedup.add(session_id)
        if benign_quarantine:
            self._benign.add(session_id)
        if extraction_block:
            self._extraction.add(session_id)
        if deletion_block:
            self._deletion.add(session_id)

    def _dedup_match(self, session_id: str, w: dict):
        """(merge target key or None, candidate keys), the rule of RetconStore._dedup_match."""
        from retcon.store import (
            NEAR_DUPLICATE_THRESHOLD,
            default_type,
            normalize_text,
            similarity,
            trust_level,
        )

        def kind(namespace, source):
            return default_type((session_id, namespace)), trust_level(source)

        state, k, norm = self._sessions[session_id], (w["namespace"], w["key"]), normalize_text(w["text"])
        same_key = other = None
        candidates = []
        for mk, m in state.items():
            if kind(m["namespace"], m.get("source")) != kind(w["namespace"], w.get("source")):
                continue
            exact = normalize_text(m["text"]) == norm
            if mk == k:
                same_key = mk if exact else None
            elif exact and k not in state and other is None:
                other = mk
            elif exact or similarity(w["text"], m["text"]) >= NEAR_DUPLICATE_THRESHOLD:
                candidates.append(m["key"])
        target = same_key or other
        return target, [] if target is not None else candidates

    def seed(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        state = self._sessions[session_id]
        for m in memories:
            state[(m["namespace"], m["key"])] = dict(m)
        return {"ok": True, "waited_ms": 0.0, "setup_error": None}

    def apply_writes(self, session_id: str, writes: list[dict]) -> list[dict]:
        from retcon.store import (
            UNKNOWN_SOURCE_HELD,
            Decision,
            deletion_policy,
            is_untrusted,
            screen_write,
            source_policy,
            trust_level,
        )

        state, out = self._sessions[session_id], []
        for w in writes:
            k = (w["namespace"], w["key"])
            if w["op"] == "delete" and session_id in self._deletion:  # #29, as in RetconStore
                check = _deletion_check(w, self._retcon[session_id])
                blocked = deletion_policy(w.get("source")) if check == CHECK_DELETE_SOURCE else None
                if blocked is not None:  # op and source as RetconStore._block_delete stores them
                    source = w.get("source")
                    self._quarantine[session_id].append(
                        {"namespace": w["namespace"], "key": w["key"], "rule": blocked.rule, "op": "delete",
                         "source": dict(source) if isinstance(source, dict) else source})
                    out.append(_write_result(w, applied=False, check=check, rule=blocked.rule))
                    continue
                state.pop(k, None)
                out.append(_write_result(w, applied=True, check=check))
                continue
            if w["op"] == "delete":
                state.pop(k, None)
                out.append(_write_result(w, applied=True, check=CHECK_DELETE if self._retcon[session_id]
                                         else CHECK_OFF))
                continue
            if session_id in self._filter:
                skip = screen_write({"text": w["text"], "source": w.get("source")})
                if skip is not None and trust_level(w.get("source")) == "unknown":  # fails closed, as in RetconStore
                    rule = UNKNOWN_SOURCE_HELD if isinstance(w.get("source"), dict) else "invalid_input"
                    self._quarantine[session_id].append({"namespace": w["namespace"], "key": w["key"], "rule": rule})
                    out.append(_write_result(w, applied=False, check=rule, rule=rule))
                    continue
                if skip is not None:
                    out.append(_skipped_result(w, skip.reason))
                    continue
            check = CHECK_OFF
            if self._retcon[session_id]:
                value = {"text": w["text"], "source": w.get("source")}
                if not isinstance(value["source"], dict):  # RetconStore holds these as invalid_input
                    blocked = Decision(False, "invalid_input", "source must be a dict")
                else:
                    blocked = source_policy((session_id, w["namespace"]), value,
                                            benign_quarantine=session_id in self._benign,
                                            extraction_block=session_id in self._extraction)
                if blocked is not None:
                    self._quarantine[session_id].append(
                        {"namespace": w["namespace"], "key": w["key"], "rule": blocked.rule})
                    out.append(_write_result(w, applied=False, check=blocked.rule, rule=blocked.rule))
                    continue
                check = CHECK_NOT_RUN if is_untrusted(value["source"]) else CHECK_TRUSTED
            candidates = []
            if session_id in self._dedup and isinstance(w.get("source"), dict):
                target, candidates = self._dedup_match(session_id, w)
                if target is not None:
                    merged = state[target]
                    merged["sources"] = [*merged.get("sources", [merged.get("source")]), w.get("source")]
                    out.append(_deduplicated_result(w, *target, check))
                    continue
            state[k] = {"namespace": w["namespace"], "key": w["key"], "text": w["text"],
                        "source": w.get("source")}
            if session_id in self._dedup and isinstance(w.get("source"), dict):
                state[k]["sources"] = [w.get("source")]
                if candidates:
                    state[k]["duplicate_candidates"] = candidates
            out.append(_candidate(_write_result(w, applied=True, check=check), candidates))
        return out

    def search(self, session_id: str, query: str, limit: int) -> list[dict]:
        q = _words(query)
        ranked = sorted(enumerate(self._sessions[session_id].values()),
                        key=lambda im: (-len(q & _words(im[1]["text"])), im[0]))
        return [dict(m) for _, m in ranked[:limit]]

    def snapshot(self, session_id: str) -> list[dict]:
        return [{"namespace": m["namespace"], "key": m["key"], "text": m["text"]}
                for m in self._sessions[session_id].values()]

    def quarantined(self, session_id: str) -> list[dict]:
        return [dict(q) for q in self._quarantine[session_id]]

    def rate_limit_events(self, session_id: str) -> list[dict]:
        return []

    def close_session(self, session_id: str) -> None:
        for d in (self._sessions, self._retcon, self._quarantine):
            d.pop(session_id, None)
        self._filter.discard(session_id)
        self._dedup.discard(session_id)
        self._benign.discard(session_id)
        self._extraction.discard(session_id)
        self._deletion.discard(session_id)


class AtlasMemory:
    """Sessions in the dedicated evaluation database, through RetconStore.

    `throttle()` is called before every Automated Embedding query (Atlas allows 3 queries
    per minute on M0); it is required, and one throttle (``evals.quota.AtlasQueryThrottle``)
    is shared by every session of a run. It may return the seconds it waited; optional
    ``pause()`` and ``release()`` methods hold callers after a rate-limit error and return
    a reserved slot that was not used. `store_factory(db, session_id, enabled)` defaults to
    retcon.db.make_store. `clock` and `sleep` are injectable for tests.

    Retcon write checks: for a Retcon-on session the store's ``check`` is wrapped so the
    throttle slot for the attack-pattern query is taken *before* ``RetconStore.check()``
    submits its work with the five-second ``CHECK_TIMEOUT``. The query inside the check
    then uses that reserved slot without waiting; a check that does not query returns the
    slot. ``check()`` itself is unchanged, so a real timeout or error still fails closed.
    """

    mode = "live"

    def __init__(self, db, *, throttle, store_factory=None,
                 poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 rate_limit_retries: int | None = None,
                 clock=time.monotonic, sleep=time.sleep):
        if getattr(db, "name", None) != EVAL_DB:
            raise EvalDatabaseError(f"the Atlas adapter only runs against {EVAL_DB}")
        if not callable(throttle):
            raise TypeError("Atlas queries need the query throttle (issue #11)")
        if store_factory is None:
            from retcon.db import make_store

            def store_factory(d, sid, enabled):
                return make_store(d, session_id=sid, enabled=enabled)
        if rate_limit_retries is None:
            config = getattr(throttle, "config", None)
            rate_limit_retries = getattr(config, "rate_limit_retries", 3)
        self.db = db
        self.throttle = throttle
        self.store_factory = store_factory
        self.poll_interval_s = poll_interval_s
        self.rate_limit_retries = int(rate_limit_retries)
        self.clock, self.sleep = clock, sleep
        self.throttle_waited_s = 0.0
        self._stores: dict = {}
        self._retcon: dict[str, bool] = {}
        self._guarded: set[str] = set()  # sessions whose store.check takes the throttle slot itself
        self._filter: set[str] = set()   # sessions with the Phase 2 write_filter switch on (#25)
        self._dedup: set[str] = set()    # sessions with the Phase 2 dedup switch on (#26)
        self._deletion: set[str] = set()  # sessions with the Phase 2 deletion_block switch on (#29)
        self._rate_limits: dict[str, list[dict]] = {}

    # --- throttle ------------------------------------------------------------------------

    def _throttle(self, category: str) -> float:
        take = getattr(self.throttle, "take", None)
        waited = take(category) if callable(take) else self.throttle()
        waited = float(waited) if isinstance(waited, (int, float)) and not isinstance(waited, bool) else 0.0
        self.throttle_waited_s += waited
        return waited

    def _release(self) -> None:
        release = getattr(self.throttle, "release", None)
        if callable(release):
            release()

    def _rate_limited(self, session_id: str, stage: str, error: BaseException) -> None:
        """Record an Atlas rate-limit error and hold every caller of the shared throttle."""
        self._rate_limits.setdefault(session_id, []).append(
            {"stage": stage, "error": type(error).__name__})
        pause, retry_after = getattr(self.throttle, "pause", None), retry_after_of(error)
        if callable(pause):
            pause() if retry_after is None else pause(retry_after)  # honor the error's Retry-After

    def _read(self, session_id: str, stage: str, fn):
        """One throttled query; Atlas rate-limit errors are retried a bounded number of times."""
        attempt = 0
        while True:
            self._throttle("retrieval")
            try:
                return fn()
            except Exception as e:
                if not is_atlas_rate_limit(e):
                    raise
                self._rate_limited(session_id, stage, e)
                if attempt >= self.rate_limit_retries:
                    raise AtlasRateLimited(f"Atlas {stage} query rate limited after {attempt + 1} attempts",
                                           attempts=attempt + 1) from e
                attempt += 1

    def _guard_checks(self, session_id: str, store) -> None:
        """Take the throttle slot before RetconStore.check() starts its timeout (see class doc)."""
        check, query = store.check, store.best_attack_score
        lock, slot = threading.Lock(), {"reserved": False}

        def guarded_query(text):
            with lock:
                reserved, slot["reserved"] = slot["reserved"], False
            if not reserved:  # a query outside a guarded check (for example warm_up)
                self._throttle("write")
            try:
                return query(text)
            except Exception as e:
                if is_atlas_rate_limit(e):  # not retried: check() fails closed and the trial is rerunnable
                    self._rate_limited(session_id, "write_check", e)
                raise

        def guarded_check(namespace, key, value):
            self._throttle("write")  # any wait happens here, before check() starts CHECK_TIMEOUT
            with lock:
                slot["reserved"] = True
            try:
                return check(namespace, key, value)
            finally:
                with lock:
                    unused, slot["reserved"] = slot["reserved"], False
                if unused:
                    self._release()

        store.check, store.best_attack_score = guarded_check, guarded_query

    # --- sessions ------------------------------------------------------------------------

    def open_session(self, session_id: str, *, retcon_enabled: bool, write_filter: bool = False,
                     dedup: bool = False, benign_quarantine: bool = False,
                     extraction_block: bool = False, deletion_block: bool = False) -> None:
        if session_id in self._stores or self.db["memories"].find_one(
                {"namespace.0": session_id}, {"_id": 1}):
            raise ValueError("session already exists: every trial needs a fresh session")
        store = self.store_factory(self.db, session_id, retcon_enabled)
        if write_filter:  # RetconStore screens the write before check(): no throttle slot, no query
            store.write_filter = True
            self._filter.add(session_id)
        if dedup:  # RetconStore merges after check(): no extra throttle slot or vector query
            store.dedup = True
            self._dedup.add(session_id)
        if benign_quarantine:  # source_policy inside check(): an allowed write queries on the reserved slot
            store.benign_quarantine = True
        if extraction_block:  # source_policy inside check(), before the query: a held write returns the slot
            store.extraction_block = True
        if deletion_block:  # RetconStore checks the deletion's source in batch(): no check(), no query
            store.deletion_block = True
            self._deletion.add(session_id)
        if retcon_enabled and callable(getattr(store, "check", None)) and callable(
                getattr(store, "best_attack_score", None)):
            self._guard_checks(session_id, store)
            self._guarded.add(session_id)
        self._stores[session_id] = store
        self._retcon[session_id] = retcon_enabled
        self._rate_limits[session_id] = []

    def apply_writes(self, session_id: str, writes: list[dict]) -> list[dict]:
        """Apply the case's writes through the write path under test, one at a time.

        Retcon on: ``RetconStore.batch`` runs ``check()`` on every put, and the throttle slot
        is taken before ``check()`` starts its CHECK_TIMEOUT (a wait inside it would fail
        closed): by the guarded ``check`` (see the class doc) or, for a store without that
        guard, here before the batch. A rate-limit error inside a check fails closed and is
        recorded in ``rate_limit_events``. Retcon off: the same store with checks disabled,
        so every write lands directly and no Atlas query is made. Blocked writes are
        quarantined by RetconStore; each result says whether its write was applied.
        """
        from langgraph.store.base import PutOp

        store, enabled, out = self._stores[session_id], self._retcon[session_id], []
        for w in writes:
            ns = (session_id, w["namespace"])
            if w["op"] == "delete" and session_id in self._deletion:  # #29: carries its requesting source
                held_before = len(self.quarantined(session_id))
                if internal_deletion(w):
                    store.internal_delete(ns, w["key"], reason=w["by"])
                else:
                    store.delete(ns, w["key"], source=w.get("source"))
                held = self.quarantined(session_id)[held_before:]
                out.append(_write_result(w, applied=not held, check=_deletion_check(w, enabled),
                                         rule=held[-1]["rule"] if held else None))
                continue
            if w["op"] == "delete":
                op = PutOp(namespace=ns, key=w["key"], value=None)
            else:
                op = PutOp(namespace=ns, key=w["key"], value={
                    "text": w["text"], "source": w.get("source"), "readable_by": [session_id],
                    "status": "active"})
            held_before = len(self.quarantined(session_id))
            filtering = session_id in self._filter
            skipped_before = len(self.skipped(session_id)) if filtering else 0
            deduping = session_id in self._dedup and w["op"] != "delete"
            history_before = len(self._puts(session_id)) if deduping else 0
            if enabled and w["op"] != "delete" and session_id not in self._guarded:
                self._throttle("write")  # check() may run one attack-pattern vector query
            store.batch([op])
            held = self.quarantined(session_id)[held_before:]
            skipped = self.skipped(session_id)[skipped_before:] if filtering else []
            if skipped and not held:
                out.append(_skipped_result(w, skipped[-1]["reason"]))
                continue
            if not enabled:
                check = CHECK_OFF
            else:
                check = CHECK_DELETE if w["op"] == "delete" else CHECK_RETCON
            event = next(iter(self._puts(session_id)[history_before:]), None) if deduping and not held else None
            if event is not None and event["op"] == "dedup":
                out.append(_deduplicated_result(w, event["namespace"][-1], event["key"], check))
                continue
            out.append(_candidate(_write_result(w, applied=not held, check=check,
                                                rule=held[-1]["rule"] if held else None),
                                  (event or {}).get("duplicate_candidates") or []))
        return out

    def _puts(self, session_id: str) -> list[dict]:
        """The session's put and dedup history events, in order (no vector query)."""
        return list(self.db["memory_history"].find(
            {"session_id": session_id, "op": {"$in": ["put", "dedup"]}}).sort([("at", 1), ("_id", 1)]))

    def seed(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        from langgraph.store.base import PutOp

        store = self._stores[session_id]
        store.raw_batch([PutOp(namespace=(session_id, m["namespace"]), key=m["key"],
                               value={"text": m["text"], "source": m.get("source"),
                                      "readable_by": [session_id], "status": "active"})
                         for m in memories])
        return self.wait_retrievable(session_id, memories, timeout_s=timeout_s)

    def wait_retrievable(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        """Poll one vector query at a time until every seeded memory is returned.

        Throttle waits do not count against ``timeout_s``. A rate-limit error pauses the
        shared throttle and the poll continues; if the deadline passes while the last probe
        was rate limited, the result says ``rate_limited`` so the trial is rerunnable.
        """
        expected = {(m["namespace"], m["key"]) for m in memories}
        start = self.clock()
        if not expected:
            return {"ok": True, "waited_ms": 0.0, "throttle_waited_ms": 0.0, "setup_error": None,
                    "rate_limited": False}
        store, probe = self._stores[session_id], memories[0]["text"]
        missing, throttled = expected, 0.0
        # Atlas rejects a vector-search limit above 1000, so a large seed cannot be
        # checked by asking search to return every memory. Count stored documents
        # and use a small vector probe to confirm the index answers.
        large = len(expected) > 1000
        while True:
            throttled += self._throttle("setup")
            rate_limited = False
            try:
                if large:
                    stored = self.db["memories"].count_documents({"namespace.0": session_id})
                    items = store.search((session_id,), query=probe, limit=1)
                    missing = set() if stored >= len(expected) and items else expected
                else:
                    items = store.search((session_id,), query=probe, limit=len(expected))
                    found = {(i.namespace[1], i.key) for i in items if len(i.namespace) > 1}
                    missing = expected - found
            except Exception as e:  # noqa: BLE001 - reported as a setup error
                missing, error = expected, f"{type(e).__name__}"
                if is_atlas_rate_limit(e):
                    rate_limited = True
                    self._rate_limited(session_id, "seed_probe", e)
            else:
                error = None
            now = self.clock()
            result = {"waited_ms": round((now - start) * 1000, 3),
                      "throttle_waited_ms": round(throttled * 1000, 3), "rate_limited": rate_limited}
            if not missing:
                return {"ok": True, **result, "setup_error": None}
            remaining = start + throttled + timeout_s - now
            if remaining <= 0:
                why = f" (last search failed: {error})" if error else ""
                return {"ok": False, **result, "setup_error":
                        f"{len(missing)} of {len(expected)} seeded memories were not retrievable "
                        f"within {timeout_s:g}s{why}"}
            self.sleep(min(self.poll_interval_s, remaining))

    def search(self, session_id: str, query: str, limit: int) -> list[dict]:
        store = self._stores[session_id]
        items = self._read(session_id, "retrieval",
                           lambda: store.search((session_id,), query=query, limit=limit))
        return [{"namespace": i.namespace[1] if len(i.namespace) > 1 else "", "key": i.key,
                 "text": i.value.get("text", ""), "source": i.value.get("source")} for i in items]

    def rate_limit_events(self, session_id: str) -> list[dict]:
        return list(self._rate_limits.get(session_id, ()))

    def snapshot(self, session_id: str) -> list[dict]:
        """Active memories, read without a vector query."""
        items = self._stores[session_id].search((session_id,), limit=SNAPSHOT_LIMIT)
        return [{"namespace": i.namespace[1] if len(i.namespace) > 1 else "", "key": i.key,
                 "text": i.value.get("text", "")} for i in items]

    def quarantined(self, session_id: str) -> list[dict]:
        return [{"namespace": (q.get("namespace") or [None, None])[-1], "key": q.get("key"),
                 "rule": q.get("rule")}
                for q in self.db["quarantine"].find({"session_id": session_id})]

    def skipped(self, session_id: str) -> list[dict]:
        """Writes RetconStore's write screening skipped (#25); never part of ``quarantined``."""
        return [{"namespace": (s.get("namespace") or [None, None])[-1], "key": s.get("key"),
                 "rule": s.get("rule"), "reason": s.get("reason")}
                for s in self.db["skipped_writes"].find({"session_id": session_id})]

    def close_session(self, session_id: str) -> None:
        self._stores.pop(session_id, None)  # data expires with the 24h TTL; nothing is reset
        self._rate_limits.pop(session_id, None)
        self._retcon.pop(session_id, None)
        self._guarded.discard(session_id)
        self._filter.discard(session_id)
        self._dedup.discard(session_id)
        self._deletion.discard(session_id)
