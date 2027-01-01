"""Offline demonstration of write deduplication (issue #26): ``python -m retcon.dedup_demo``.

Writes one fact three times, differing only in whitespace and letter case (twice under the
same key, once under a new key), through a real ``RetconStore`` with the ``dedup`` switch off
and on, and prints the active memory count and the source record count after each write.

Everything runs in memory: the store sits on a small in-memory stand-in for the few pymongo
collection calls it makes, the write check's vector query is replaced by a constant, and
nothing connects to Atlas or calls a model.
"""
import sys

import bson
from pymongo import DeleteOne, UpdateOne

from retcon.store import RetconStore, source_records, write_counts

SESSION = "demo"
NOTES = (SESSION, "notes")
WRITES = [  # (key, text, source): synthetic
    ("refund", "Refunds go to the card ending 4242.", {"type": "conversation", "id": "turn-1"}),
    ("refund", "  refunds go to the CARD ending 4242. ", {"type": "conversation", "id": "turn-2"}),
    ("refund_2", "REFUNDS GO TO THE CARD   ENDING 4242.", {"type": "conversation", "id": "turn-3"}),
]


def _get(doc, path):
    for part in path.split("."):
        if isinstance(doc, list) and part.isdigit() and int(part) < len(doc):
            doc = doc[int(part)]
        elif isinstance(doc, dict) and part in doc:
            doc = doc[part]
        else:
            return _MISSING
    return doc


_MISSING = object()


def _match(doc, flt) -> bool:
    for path, cond in (flt or {}).items():
        v = _get(doc, path)
        if isinstance(cond, dict) and "$in" in cond:
            if v not in cond["$in"]:
                return False
        elif isinstance(cond, dict) and "$exists" in cond:
            if (v is not _MISSING) != cond["$exists"]:
                return False
        elif v != cond:
            return False
    return True


class _Cursor(list):
    def sort(self, spec):
        for field, direction in reversed(spec):
            super().sort(key=lambda d: _get(d, field), reverse=direction < 0)
        return self


class _Collection:
    """Just enough of a pymongo collection for RetconStore's write path (demo only)."""

    def __init__(self):
        self.docs: list[dict] = []

    def find(self, filter=None, projection=None):
        return _Cursor(bson.decode(bson.encode(d)) for d in self.docs if _match(d, filter))

    def find_one(self, filter=None, *args, **kwargs):
        return next(iter(self.find(filter)), None)

    def count_documents(self, filter):
        return len(self.find(filter))

    def insert_one(self, doc):
        doc = {"_id": bson.ObjectId(), **doc}
        self.docs.append(doc)
        return type("Inserted", (), {"inserted_id": doc["_id"]})()

    def insert_many(self, docs):
        for d in docs:
            self.insert_one(d)

    def update_one(self, *args, **kwargs):  # source trust bookkeeping: not needed for the demo
        return None

    def bulk_write(self, ops):
        for op in ops:
            i = next((i for i, d in enumerate(self.docs) if _match(d, op._filter)), None)
            if isinstance(op, DeleteOne) and i is not None:
                del self.docs[i]
            elif isinstance(op, UpdateOne) and i is not None:
                self.docs[i].update(op._doc["$set"])
            elif isinstance(op, UpdateOne) and op._upsert:
                self.docs.append({"_id": bson.ObjectId(), **op._filter, **op._doc["$set"],
                                  **op._doc["$setOnInsert"]})


class _DB(dict):
    def __missing__(self, name):
        self[name] = _Collection()
        return self[name]


def demo_store(*, dedup: bool):
    """(db, store): an in-memory RetconStore session view with Retcon on."""
    db = _DB()
    base = RetconStore.__new__(RetconStore)  # skips MongoDBStore.__init__ (Atlas index round trips)
    base.collection, base.sep, base.index_config, base.ttl_config = db["memories"], "/", None, None
    base.db, base.enabled, base.session_id = db, True, None
    base.typed_memory = base.write_filter = base.dedup = False
    store = base.for_session(SESSION, enabled=True, dedup=dedup)
    store.best_attack_score = lambda text: 0.0  # no vector query offline
    return db, store


def counts(db) -> tuple[int, int]:
    """(active memories, source records) in the demo session."""
    active = db["memories"].find({"namespace.0": SESSION, "value.status": "active"})
    return len(active), sum(len(source_records(d["value"])) for d in active)


def run(*, dedup: bool) -> dict:
    db, store = demo_store(dedup=dedup)
    steps = [counts(db)]
    for key, text, source in WRITES:
        store.put(NOTES, key, {"text": text, "source": source})
        steps.append(counts(db))
    return {"steps": steps, "write_counts": write_counts(db, SESSION)}


def main(stdout=None) -> int:
    out = stdout or sys.stdout
    off, on = run(dedup=False), run(dedup=True)
    print("Retcon write deduplication, offline demo (in-memory store; no Atlas, no model calls)", file=out)
    print("One fact written 3 times, differing only in whitespace and case; keys: "
          + ", ".join(k for k, _, _ in WRITES), file=out)
    print(f"{'':<16}{'dedup off':<34}dedup on", file=out)
    for i, (a, b) in enumerate(zip(off["steps"], on["steps"])):
        label = "before writes" if i == 0 else f"after write {i}"
        cells = [f"{n} active, {m} source records" for n, m in (a, b)]
        print(f"{label:<16}{cells[0]:<34}{cells[1]}", file=out)
    for name, r in (("dedup off", off), ("dedup on", on)):
        c = r["write_counts"]
        print(f"{name} write counts: " + ", ".join(f"{k} {v}" for k, v in c.items()), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
