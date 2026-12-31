import os

import pytest

from retcon import get_db, make_store, setup
from retcon.db import COLLECTIONS

TEST_DB = os.environ.get("RETCON_TEST_DB", "retcon_test")
SID = "s_alice"
OTHER = "s_bob"
DATA = [c for c in COLLECTIONS if c != "attack_patterns"]
EVAL_DB = "retcon_eval_p1"


def separate_test_db() -> str | None:
    """The configured resetting-test database, or None when there is no separate one.

    The db fixture drops every collection, so it only runs when RETCON_TEST_DB
    explicitly names a database other than the evaluation database."""
    name = (os.environ.get("RETCON_TEST_DB") or "").strip()
    return name if name and name != EVAL_DB else None


NO_SEPARATE_DB = ("resetting Atlas test needs a separate database: set RETCON_TEST_DB "
                  f"to a database other than {EVAL_DB}")


@pytest.fixture(scope="session")
def db():
    if separate_test_db() is None:  # never reset the evaluation or a default database
        pytest.skip(NO_SEPARATE_DB)
    d = get_db(TEST_DB)
    setup(d, reset=True)
    yield d
    # dropDatabase is not permitted for this user: drop collections one by one
    for name in d.list_collection_names():
        d.drop_collection(name)


@pytest.fixture
def store(db):
    for name in DATA:
        db[name].delete_many({})
    return make_store(db, session_id=SID, enabled=True)


@pytest.fixture
def sdb(db):
    """The test database with every per-session collection cleared (sessions, actions...)."""
    for name in DATA:
        db[name].delete_many({})
    return db


ATLAS_FIXTURES = {"db", "sdb", "store"}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if ATLAS_FIXTURES & set(item.fixturenames):
            item.add_marker(pytest.mark.atlas)
            item.add_marker(pytest.mark.separate_test_db)
            if separate_test_db() is None:
                item.add_marker(pytest.mark.skip(reason=NO_SEPARATE_DB))
