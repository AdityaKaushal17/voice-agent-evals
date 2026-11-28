"""Runs only when TEST_DATABASE_URL points at a throwaway Postgres. Never point it at prod.

It applies schema + seed, then checks the agent_ro role can read but not write,
and can log a callback only through the insert-only function.
"""

import datetime as dt
import os
import secrets

import pytest

pytestmark = pytest.mark.integration
DATABASE_URL = os.environ.get("TEST_DATABASE_URL")


@pytest.fixture(scope="module")
def agent_conn():
    if not DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL not set")
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from db.seed import apply, generate

    pw = secrets.token_urlsafe(16)
    apply(DATABASE_URL, generate(dt.date(2026, 11, 28)), pw)
    info = conninfo_to_dict(DATABASE_URL)
    info.update(user="agent_ro", password=pw)
    with psycopg.connect(make_conninfo(**info), autocommit=True) as conn:
        yield conn


def test_agent_can_read(agent_conn):
    n = agent_conn.execute("select count(*) from emi.customers").fetchone()[0]
    assert n == 40


def test_agent_cannot_write_tables(agent_conn):
    import psycopg

    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        agent_conn.execute("update emi.loans set outstanding = 0")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        agent_conn.execute(
            "insert into emi.callback_requests (customer_id, reason) values (1, 'xyz')"
        )


def test_agent_cannot_read_callbacks(agent_conn):
    import psycopg

    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        agent_conn.execute("select * from emi.callback_requests")


def test_agent_can_request_callback(agent_conn):
    new_id = agent_conn.execute("select emi.request_callback(1, 'wants to discuss foreclosure')")
    assert new_id.fetchone()[0] >= 1


def test_callback_rejects_unknown_customer(agent_conn):
    import psycopg

    with pytest.raises(psycopg.errors.RaiseException):
        agent_conn.execute("select emi.request_callback(99999, 'nope nope')")


def test_smoke_script_checks_pass(agent_conn):
    # Same checks `python -m db.smoke` runs against live Supabase.
    from db.smoke import MUST_BE_DENIED, run_checks

    checks = run_checks(agent_conn)
    assert len(checks) == len(MUST_BE_DENIED) + 2
    assert [c for c in checks if not c.ok] == []
