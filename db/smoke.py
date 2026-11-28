"""Smoke-check the live agent role: it can read, can't write, and can log a callback.

Connects with AGENT_DATABASE_URL, the same role the agent uses (agent_ro). Run it
after `python -m db.seed`:

    uv run python -m db.smoke        # or: make db-smoke

Through Supabase's pooler the username is agent_ro.<project-ref>, not agent_ro.

Prints one PASS/FAIL line per check (never the connection string) and exits
non-zero if any check fails. Forbidden statements run inside a transaction that
is always rolled back, so a broken grant can't change data. The callback check
really inserts one 'smoke test' row; re-seeding clears it.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

from db.seed import N_CUSTOMERS

# agent_ro must get insufficient_privilege (SQLSTATE 42501) on every one of these:
# no direct writes anywhere, and no reading other callers' callback requests.
MUST_BE_DENIED = [
    "update emi.loans set outstanding = 0",
    "delete from emi.payments",
    "insert into emi.callback_requests (customer_id, reason) values (1, 'direct insert')",
    "select * from emi.callback_requests",
]


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def run_checks(conn) -> list[Check]:
    """Run every check on an autocommit psycopg connection opened as agent_ro."""
    import psycopg

    def fail(e: psycopg.Error) -> str:
        return f"error: {e.diag.message_primary} [SQLSTATE {e.sqlstate}]"

    checks = []
    name = "select count(*) from emi.customers"
    try:
        n = conn.execute(name).fetchone()[0]
        checks.append(Check(name, n == N_CUSTOMERS, f"{n} rows (want {N_CUSTOMERS})"))
    except psycopg.Error as e:
        checks.append(Check(name, False, fail(e)))

    for stmt in MUST_BE_DENIED:
        try:
            with conn.transaction(force_rollback=True):
                conn.execute(stmt)
            checks.append(Check(stmt, False, "ALLOWED (rolled back) - grants are too wide"))
        except psycopg.errors.InsufficientPrivilege as e:
            checks.append(Check(stmt, True, f"denied: {e.diag.message_primary} [{e.sqlstate}]"))
        except psycopg.Error as e:
            checks.append(Check(stmt, False, fail(e)))

    name = "select emi.request_callback(1, 'smoke test')"
    try:
        new_id = conn.execute(name).fetchone()[0]
        checks.append(Check(name, isinstance(new_id, int), f"returned callback id {new_id}"))
    except psycopg.Error as e:
        checks.append(Check(name, False, fail(e)))
    return checks


def _redact(msg: str) -> str:
    # Supabase pooler usernames carry the project ref: agent_ro.<20 chars>.
    return re.sub(r"\b(agent_ro|postgres)\.[a-z0-9]{20}\b", r"\1.<project-ref>", msg)


def main() -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    url = os.environ.get("AGENT_DATABASE_URL")
    if not url:
        print("AGENT_DATABASE_URL is not set (see .env.example).", file=sys.stderr)
        return 2

    import psycopg

    try:
        with psycopg.connect(url, autocommit=True, connect_timeout=15) as conn:
            user = conn.execute("select current_user").fetchone()[0]
            checks = run_checks(conn)
    except psycopg.Error as e:
        print(f"FAIL  could not connect or run checks: {_redact(str(e)).strip()}", file=sys.stderr)
        return 1

    print(f"connected as Postgres role: {user}")
    for c in checks:
        print(f"{'PASS' if c.ok else 'FAIL'}  {c.name}\n      -> {c.detail}")
    failed = sum(not c.ok for c in checks)
    print(f"{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
