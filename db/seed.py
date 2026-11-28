"""Seed Supabase Postgres with synthetic EMI customers (PLAN.md section 4).

All data is synthetic and generated from a fixed random seed, so the same
reference date always produces the same rows. The eval scorer relies on that
to check every amount the agent says against the DB.

Usage:
    python -m db.seed --dry-run            # print the SQL, touch nothing
    python -m db.seed                      # apply schema.sql + seed (needs DATABASE_URL)
    python -m db.seed --as-of 2026-12-01   # pin the reference date

Env:
    DATABASE_URL       admin connection (Supabase "postgres" user). Required unless --dry-run.
    AGENT_DB_PASSWORD  if set, enables LOGIN on the agent_ro role with this password.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import sys
from dataclasses import astuple, dataclass, fields
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SEED = 20261128
N_CUSTOMERS = 40

FIRST = [
    "Aarav", "Vivaan", "Aditya", "Ishaan", "Arjun", "Kabir", "Rohan", "Karan",
    "Ananya", "Diya", "Saanvi", "Meera", "Priya", "Neha", "Kavya", "Pooja",
    "Suresh", "Ramesh", "Lakshmi", "Geeta", "Imran", "Farah", "Harpreet", "Joseph",
]  # fmt: skip
LAST = [
    "Verma", "Iyer", "Nair", "Reddy", "Gupta", "Singh", "Khan", "Das",
    "Patel", "Menon", "Joshi", "Kulkarni", "Bose", "Chatterjee", "Fernandes", "Gill",
]  # fmt: skip
PRODUCTS = {
    # product: (principal range, annual rate, tenure months)
    "two_wheeler_loan": ((60_000, 150_000), Decimal("0.11"), 24),
    "personal_loan": ((50_000, 500_000), Decimal("0.14"), 36),
    "consumer_durable_loan": ((15_000, 80_000), Decimal("0.0"), 12),
    "car_loan": ((400_000, 1_200_000), Decimal("0.095"), 60),
}

CENT = Decimal("0.01")


@dataclass(frozen=True)
class Customer:
    id: int
    full_name: str
    phone_last4: str
    dob: dt.date
    language_pref: str


@dataclass(frozen=True)
class Loan:
    id: int
    customer_id: int
    product: str
    principal: Decimal
    emi_amount: Decimal
    next_due_date: dt.date | None
    outstanding: Decimal
    penalty: Decimal
    status: str


@dataclass(frozen=True)
class Payment:
    id: int
    loan_id: int
    paid_on: dt.date
    amount: Decimal


@dataclass
class Dataset:
    customers: list[Customer]
    loans: list[Loan]
    payments: list[Payment]


def emi_for(principal: Decimal, annual_rate: Decimal, months: int) -> Decimal:
    """Standard reducing-balance EMI; zero-interest products split evenly."""
    if annual_rate == 0:
        return (principal / months).quantize(CENT, ROUND_HALF_UP)
    r = annual_rate / 12
    factor = (1 + r) ** months
    return (principal * r * factor / (factor - 1)).quantize(CENT, ROUND_HALF_UP)


def add_months(d: dt.date, n: int) -> dt.date:
    month = d.month - 1 + n
    year = d.year + month // 12
    month = month % 12 + 1
    return dt.date(year, month, min(d.day, 28))


def generate(as_of: dt.date, seed: int = SEED) -> Dataset:
    """Build the synthetic dataset. Deterministic for a given (as_of, seed)."""
    rng = random.Random(seed)
    customers: list[Customer] = []
    used_last4: set[str] = set()

    def new_last4() -> str:
        while True:
            v = f"{rng.randint(0, 9999):04d}"
            if v not in used_last4:
                used_last4.add(v)
                return v

    def rand_dob() -> dt.date:
        return dt.date(rng.randint(1955, 2003), rng.randint(1, 12), rng.randint(1, 28))

    for i in range(1, N_CUSTOMERS + 1):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        lang = "hinglish" if rng.random() < 0.35 else "en"
        customers.append(Customer(i, name, new_last4(), rand_dob(), lang))

    # Tricky case 1: two customers with the same full name (ids 1 and 2).
    customers[1] = Customer(2, customers[0].full_name, customers[1].phone_last4,
                            customers[1].dob, customers[1].language_pref)  # fmt: skip
    # Tricky case 2: same phone_last4 as customer 3, different DOB (id 4).
    # Verification must need BOTH fields to pick the right person.
    customers[3] = Customer(4, customers[3].full_name, customers[2].phone_last4,
                            customers[3].dob, customers[3].language_pref)  # fmt: skip

    loans: list[Loan] = []
    payments: list[Payment] = []

    def add_loan(customer_id: int, status: str) -> None:
        product = rng.choice(list(PRODUCTS))
        (lo, hi), rate, tenure = PRODUCTS[product]
        principal = Decimal(rng.randrange(lo, hi, 1000))
        emi = emi_for(principal, rate, tenure)
        start = add_months(as_of, -rng.randint(3, tenure - 1))
        if status == "closed":
            paid_n = tenure
            start = add_months(as_of, -tenure - rng.randint(1, 6))
        elif status == "overdue":
            paid_n = rng.randint(1, tenure - 3)
            # Anchor so the missed instalment fell due 1-3 months before as_of.
            start = add_months(as_of, -(paid_n + 1 + rng.randint(1, 3)))
        else:
            paid_n = max(1, (as_of.year - start.year) * 12 + as_of.month - start.month)
            paid_n = min(paid_n, tenure - 1)

        loan_id = len(loans) + 1
        for k in range(paid_n):
            payments.append(Payment(len(payments) + 1, loan_id, add_months(start, k + 1), emi))

        remaining = tenure - paid_n
        # "outstanding" = remaining instalments payable (plus penalty, if any).
        outstanding = (emi * remaining).quantize(CENT)
        penalty = Decimal("0")
        if status == "closed":
            next_due = None
            outstanding = Decimal("0.00")
        elif status == "overdue":
            next_due = add_months(start, paid_n + 1)  # already in the past
            penalty = (emi * Decimal("0.02") * rng.randint(1, 3)).quantize(CENT)
            outstanding += penalty
        else:
            next_due = add_months(start, paid_n + 1)
            if next_due <= as_of:
                next_due = add_months(as_of, 1)
        loans.append(Loan(loan_id, customer_id, product, principal, emi,
                          next_due, outstanding, penalty, status))  # fmt: skip

    for c in customers:
        roll = rng.random()
        status = "active" if roll < 0.65 else "overdue" if roll < 0.85 else "closed"
        add_loan(c.id, status)

    # Guarantee the tricky cases exist regardless of the dice:
    add_loan(5, "closed")  # a closed loan
    add_loan(6, "overdue")  # an overdue loan with a penalty
    add_loan(7, "active")  # customer 7 has two active loans
    add_loan(7, "active")

    return Dataset(customers, loans, payments)


def _lit(v: object) -> str:
    if v is None:
        return "null"
    if isinstance(v, (int, Decimal)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def _insert(table: str, rows: list) -> str:
    if not rows:
        return ""
    cols = ", ".join(f.name for f in fields(rows[0]))
    values = ",\n  ".join("(" + ", ".join(_lit(v) for v in astuple(r)) + ")" for r in rows)
    return f"insert into emi.{table} ({cols}) values\n  {values};\n"


def to_sql(data: Dataset) -> str:
    parts = [
        _insert("customers", data.customers),
        _insert("loans", data.loans),
        _insert("payments", data.payments),
    ]
    for table in ("customers", "loans", "payments"):
        parts.append(
            f"select setval(pg_get_serial_sequence('emi.{table}', 'id'), "
            f"(select max(id) from emi.{table}));\n"
        )
    return "\n".join(parts)


def apply(database_url: str, data: Dataset, agent_password: str | None) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(database_url, autocommit=False) as conn:
        conn.execute(SCHEMA_PATH.read_text())
        conn.execute(to_sql(data))
        if agent_password:
            conn.execute(
                sql.SQL("alter role agent_ro login password {}").format(sql.Literal(agent_password))
            )
        conn.commit()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dry-run", action="store_true", help="print SQL instead of applying it")
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
    args = p.parse_args(argv)

    data = generate(args.as_of)
    if args.dry_run:
        print(SCHEMA_PATH.read_text())
        print(to_sql(data))
        return 0

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("DATABASE_URL is not set (see .env.example).", file=sys.stderr)
        return 2
    apply(url, data, os.environ.get("AGENT_DB_PASSWORD"))
    print(
        f"Seeded {len(data.customers)} customers, {len(data.loans)} loans, "
        f"{len(data.payments)} payments (as of {args.as_of})."
    )
    if not os.environ.get("AGENT_DB_PASSWORD"):
        print("Note: AGENT_DB_PASSWORD not set, so agent_ro still can't log in.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
