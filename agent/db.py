"""Account data for the agent, read as the agent_ro role (AGENT_DATABASE_URL).

Synchronous on purpose: the tools call it through asyncio.to_thread, so a DB round
trip never blocks the audio loop, and tests can swap in a plain fake. Every method
that takes a customer_id gets it from a successful verify_identity, never from the LLM.

Through Supabase's pooler the username is agent_ro.<project-ref>.
"""

from __future__ import annotations

import datetime as dt
import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import psycopg


@dataclass(frozen=True)
class NextEmi:
    loan_id: int
    product: str
    status: str  # active | overdue | closed
    emi_amount: Decimal
    next_due_date: dt.date | None  # None once the loan is closed
    penalty: Decimal


@dataclass(frozen=True)
class Outstanding:
    loan_id: int
    product: str
    status: str
    outstanding: Decimal  # includes any late penalty
    penalty: Decimal


@dataclass(frozen=True)
class LastPayment:
    loan_id: int
    product: str
    status: str
    paid_on: dt.date | None  # None if nothing has been paid yet
    amount: Decimal | None


class Repository(Protocol):
    """What the tools need. EmiRepository implements it; tests use a fake."""

    def find_customer(self, phone_last4: str, dob: dt.date) -> int | None: ...
    def next_emi(self, customer_id: int) -> list[NextEmi]: ...
    def outstanding(self, customer_id: int) -> list[Outstanding]: ...
    def last_payment(self, customer_id: int) -> list[LastPayment]: ...
    def log_callback(self, customer_id: int, reason: str) -> int: ...


class EmiRepository:
    """One lazily opened connection per call, autocommit, reconnects once on a dropped link."""

    def __init__(self, conninfo: str, *, connect_timeout: int = 5) -> None:
        self._conninfo = conninfo
        self._connect_timeout = connect_timeout
        self._conn: psycopg.Connection | None = None
        self._lock = threading.Lock()

    def connect(self) -> None:
        """Open the connection now (e.g. while the greeting plays) instead of on first use."""
        with self._lock:
            self._ensure()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _ensure(self) -> psycopg.Connection:
        import psycopg

        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(
                self._conninfo,
                autocommit=True,
                connect_timeout=self._connect_timeout,
                prepare_threshold=None,  # no server-side prepared statements: pooler-safe
            )
        return self._conn

    def _rows(self, query: str, params: tuple[Any, ...], *, retry: bool = True) -> list[tuple]:
        import psycopg

        with self._lock:
            try:
                return self._ensure().execute(query, params).fetchall()
            except psycopg.OperationalError:
                self._conn = None  # stale or dropped connection
                if not retry:  # never replay a write: it may have gone through
                    raise
                return self._ensure().execute(query, params).fetchall()

    def find_customer(self, phone_last4: str, dob: dt.date) -> int | None:
        rows = self._rows(
            "select id from emi.customers where phone_last4 = %s and dob = %s limit 2",
            (phone_last4, dob),
        )
        return rows[0][0] if len(rows) == 1 else None  # ambiguous match = no match

    def next_emi(self, customer_id: int) -> list[NextEmi]:
        rows = self._rows(
            "select id, product, status, emi_amount, next_due_date, penalty "
            "from emi.loans where customer_id = %s order by id",
            (customer_id,),
        )
        return [NextEmi(*r) for r in rows]

    def outstanding(self, customer_id: int) -> list[Outstanding]:
        rows = self._rows(
            "select id, product, status, outstanding, penalty "
            "from emi.loans where customer_id = %s order by id",
            (customer_id,),
        )
        return [Outstanding(*r) for r in rows]

    def last_payment(self, customer_id: int) -> list[LastPayment]:
        rows = self._rows(
            """
            select l.id, l.product, l.status, p.paid_on, p.amount
            from emi.loans l
            left join lateral (
                select paid_on, amount from emi.payments
                where loan_id = l.id order by paid_on desc, id desc limit 1
            ) p on true
            where l.customer_id = %s
            order by l.id
            """,
            (customer_id,),
        )
        return [LastPayment(*r) for r in rows]

    def log_callback(self, customer_id: int, reason: str) -> int:
        rows = self._rows("select emi.request_callback(%s, %s)", (customer_id, reason), retry=False)
        return rows[0][0]
