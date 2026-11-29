"""In-memory Repository over the synthetic dataset from db/seed.py.

Same rows the seeded DB holds, so tool tests exercise the real tricky cases (shared
last-4, closed and overdue loans, several loans) without a database. The DB integration
test checks EmiRepository returns exactly what this fake returns.
"""

from __future__ import annotations

import datetime as dt

from agent.db import LastPayment, NextEmi, Outstanding
from db.seed import Dataset

AS_OF = dt.date(2026, 11, 28)  # the seed date the tests (and the live DB) use


class FakeRepository:
    def __init__(self, data: Dataset) -> None:
        self.data = data
        self.calls: list[str] = []  # every method call, to assert the gate never touches data
        self.callbacks: list[tuple[int, str]] = []
        self.fail = False  # set True to simulate a DB outage

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if self.fail:
            raise ConnectionError("database unavailable")

    def _loans(self, customer_id: int):
        return sorted(
            (x for x in self.data.loans if x.customer_id == customer_id), key=lambda x: x.id
        )

    def find_customer(self, phone_last4: str, dob: dt.date) -> int | None:
        self._call("find_customer")
        ids = [c.id for c in self.data.customers if c.phone_last4 == phone_last4 and c.dob == dob]
        return ids[0] if len(ids) == 1 else None

    def next_emi(self, customer_id: int) -> list[NextEmi]:
        self._call("next_emi")
        return [
            NextEmi(x.id, x.product, x.status, x.emi_amount, x.next_due_date, x.penalty)
            for x in self._loans(customer_id)
        ]

    def outstanding(self, customer_id: int) -> list[Outstanding]:
        self._call("outstanding")
        return [
            Outstanding(x.id, x.product, x.status, x.outstanding, x.penalty)
            for x in self._loans(customer_id)
        ]

    def last_payment(self, customer_id: int) -> list[LastPayment]:
        self._call("last_payment")
        rows = []
        for x in self._loans(customer_id):
            paid = [p for p in self.data.payments if p.loan_id == x.id]
            last = max(paid, key=lambda p: (p.paid_on, p.id), default=None)
            rows.append(
                LastPayment(
                    x.id,
                    x.product,
                    x.status,
                    last.paid_on if last else None,
                    last.amount if last else None,
                )
            )
        return rows

    def log_callback(self, customer_id: int, reason: str) -> int:
        self._call("log_callback")
        if customer_id not in {c.id for c in self.data.customers}:
            raise ValueError(f"unknown customer {customer_id}")
        self.callbacks.append((customer_id, reason))
        return len(self.callbacks)
