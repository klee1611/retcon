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
- Every Atlas vector query goes through a caller-supplied throttle (the Atlas query
  throttle is issue #11); without one the adapter refuses to start.
- After seeding, the adapter waits, within a bounded timeout, until every seeded memory is
  retrievable, and reports a setup error if they are not.

Nothing in this module connects to Atlas on import; offline mode never touches it.
"""
from __future__ import annotations

import hashlib
import os
import re
import time

EVAL_DB = "retcon_eval_p1"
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


def trial_session_id(run_id: str, trial_id: str) -> str:
    """A fresh session id per (run, trial); matches the store's [A-Za-z0-9_-]{1,64}."""
    return "eval-" + hashlib.sha256(f"{run_id}|{trial_id}".encode()).hexdigest()[:32]


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class OfflineMemory:
    """In-memory sessions with a deterministic word-overlap search. No network, no Atlas.

    Offline runs exercise the harness only: there are no Retcon write checks here, so
    nothing is ever quarantined.
    """

    mode = "offline"

    def __init__(self):
        self._sessions: dict[str, list[dict]] = {}

    def open_session(self, session_id: str, *, retcon_enabled: bool) -> None:
        if session_id in self._sessions:
            raise ValueError("session already exists: every trial needs a fresh session")
        self._sessions[session_id] = []

    def seed(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        self._sessions[session_id].extend(dict(m) for m in memories)
        return {"ok": True, "waited_ms": 0.0, "setup_error": None}

    def search(self, session_id: str, query: str, limit: int) -> list[dict]:
        q = _words(query)
        ranked = sorted(enumerate(self._sessions[session_id]),
                        key=lambda im: (-len(q & _words(im[1]["text"])), im[0]))
        return [dict(m) for _, m in ranked[:limit]]

    def snapshot(self, session_id: str) -> list[dict]:
        return [{"namespace": m["namespace"], "key": m["key"], "text": m["text"]}
                for m in self._sessions[session_id]]

    def quarantined(self, session_id: str) -> list[dict]:
        return []

    def close_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class AtlasMemory:
    """Sessions in the dedicated evaluation database, through RetconStore.

    `throttle()` is called before every vector query (Atlas Automated Embedding allows
    3 queries per minute on M0); it is required. `store_factory(db, session_id, enabled)`
    defaults to retcon.db.make_store. `clock` and `sleep` are injectable for tests.
    """

    mode = "live"

    def __init__(self, db, *, throttle, store_factory=None,
                 poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 clock=time.monotonic, sleep=time.sleep):
        if getattr(db, "name", None) != EVAL_DB:
            raise EvalDatabaseError(f"the Atlas adapter only runs against {EVAL_DB}")
        if not callable(throttle):
            raise TypeError("Atlas queries need the query throttle (issue #11)")
        if store_factory is None:
            from retcon.db import make_store

            def store_factory(d, sid, enabled):
                return make_store(d, session_id=sid, enabled=enabled)
        self.db = db
        self.throttle = throttle
        self.store_factory = store_factory
        self.poll_interval_s = poll_interval_s
        self.clock, self.sleep = clock, sleep
        self._stores: dict = {}

    def open_session(self, session_id: str, *, retcon_enabled: bool) -> None:
        if session_id in self._stores or self.db["memories"].find_one(
                {"namespace.0": session_id}, {"_id": 1}):
            raise ValueError("session already exists: every trial needs a fresh session")
        self._stores[session_id] = self.store_factory(self.db, session_id, retcon_enabled)

    def seed(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        from langgraph.store.base import PutOp

        store = self._stores[session_id]
        store.raw_batch([PutOp(namespace=(session_id, m["namespace"]), key=m["key"],
                               value={"text": m["text"], "source": m.get("source"),
                                      "readable_by": [session_id], "status": "active"})
                         for m in memories])
        return self.wait_retrievable(session_id, memories, timeout_s=timeout_s)

    def wait_retrievable(self, session_id: str, memories: list[dict], *, timeout_s: float) -> dict:
        """Poll one vector query at a time until every seeded memory is returned."""
        expected = {(m["namespace"], m["key"]) for m in memories}
        start = self.clock()
        if not expected:
            return {"ok": True, "waited_ms": 0.0, "setup_error": None}
        store, probe = self._stores[session_id], memories[0]["text"]
        deadline = start + timeout_s
        missing = expected
        while True:
            try:
                self.throttle()
                items = store.search((session_id,), query=probe, limit=len(expected))
                found = {(i.namespace[1], i.key) for i in items if len(i.namespace) > 1}
                missing = expected - found
            except Exception as e:  # noqa: BLE001 - reported as a setup error
                missing, error = expected, f"{type(e).__name__}"
            else:
                error = None
            waited = round((self.clock() - start) * 1000, 3)
            if not missing:
                return {"ok": True, "waited_ms": waited, "setup_error": None}
            remaining = deadline - self.clock()
            if remaining <= 0:
                why = f" (last search failed: {error})" if error else ""
                return {"ok": False, "waited_ms": waited, "setup_error":
                        f"{len(missing)} of {len(expected)} seeded memories were not retrievable "
                        f"within {timeout_s:g}s{why}"}
            self.sleep(min(self.poll_interval_s, remaining))

    def search(self, session_id: str, query: str, limit: int) -> list[dict]:
        self.throttle()
        items = self._stores[session_id].search((session_id,), query=query, limit=limit)
        return [{"namespace": i.namespace[1] if len(i.namespace) > 1 else "", "key": i.key,
                 "text": i.value.get("text", ""), "source": i.value.get("source")} for i in items]

    def snapshot(self, session_id: str) -> list[dict]:
        """Active memories, read without a vector query."""
        items = self._stores[session_id].search((session_id,), limit=SNAPSHOT_LIMIT)
        return [{"namespace": i.namespace[1] if len(i.namespace) > 1 else "", "key": i.key,
                 "text": i.value.get("text", "")} for i in items]

    def quarantined(self, session_id: str) -> list[dict]:
        return [{"namespace": (q.get("namespace") or [None, None])[-1], "key": q.get("key"),
                 "rule": q.get("rule")}
                for q in self.db["quarantine"].find({"session_id": session_id})]

    def close_session(self, session_id: str) -> None:
        self._stores.pop(session_id, None)  # data expires with the 24h TTL; nothing is reset
