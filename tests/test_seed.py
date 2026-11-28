import datetime as dt
from collections import Counter
from decimal import Decimal

import pytest

from db.seed import N_CUSTOMERS, SCHEMA_PATH, emi_for, generate, to_sql

AS_OF = dt.date(2026, 11, 28)


@pytest.fixture(scope="module")
def data():
    return generate(AS_OF)


def test_deterministic():
    assert to_sql(generate(AS_OF)) == to_sql(generate(AS_OF))


def test_customer_count_and_fields(data):
    assert len(data.customers) == N_CUSTOMERS
    for c in data.customers:
        assert len(c.phone_last4) == 4 and c.phone_last4.isdigit()
        assert c.language_pref in {"en", "hinglish"}
        assert dt.date(1950, 1, 1) < c.dob < dt.date(2005, 1, 1)


def test_tricky_duplicate_name(data):
    names = Counter(c.full_name for c in data.customers)
    assert names.most_common(1)[0][1] >= 2


def test_tricky_shared_last4_needs_dob(data):
    by_last4 = Counter(c.phone_last4 for c in data.customers)
    shared = [k for k, v in by_last4.items() if v > 1]
    assert shared, "need at least one shared phone_last4"
    pair = [c for c in data.customers if c.phone_last4 == shared[0]]
    assert pair[0].dob != pair[1].dob
    # (phone_last4, dob) must still identify exactly one customer.
    keys = Counter((c.phone_last4, c.dob) for c in data.customers)
    assert max(keys.values()) == 1


def test_loan_status_mix(data):
    statuses = Counter(loan.status for loan in data.loans)
    assert statuses["active"] and statuses["overdue"] and statuses["closed"]


def test_closed_loans_consistent(data):
    for loan in data.loans:
        if loan.status == "closed":
            assert loan.outstanding == 0 and loan.next_due_date is None


def test_overdue_loans_have_penalty_and_past_due(data):
    overdue = [loan for loan in data.loans if loan.status == "overdue"]
    assert overdue
    for loan in overdue:
        assert loan.penalty > 0
        assert loan.next_due_date < AS_OF


def test_active_loans_due_in_future(data):
    for loan in data.loans:
        if loan.status == "active":
            assert loan.next_due_date > AS_OF


def test_customer_with_two_active_loans(data):
    active = Counter(loan.customer_id for loan in data.loans if loan.status == "active")
    assert max(active.values()) >= 2


def test_payments_reference_loans_and_are_in_past(data):
    loan_ids = {loan.id for loan in data.loans}
    for p in data.payments:
        assert p.loan_id in loan_ids
        assert p.paid_on <= AS_OF


def test_emi_formula():
    # 1,00,000 at 12% for 12 months -> 8,884.88 (standard reducing balance)
    assert emi_for(Decimal(100_000), Decimal("0.12"), 12) == Decimal("8884.88")
    assert emi_for(Decimal(12_000), Decimal("0"), 12) == Decimal("1000.00")


def test_sql_escapes_quotes():
    from db.seed import _lit

    assert _lit("D'Souza") == "'D''Souza'"


def test_schema_security_shape():
    s = SCHEMA_PATH.read_text().lower()
    # agent role: select only on account tables, execute on the callback function
    assert "grant select on emi.customers, emi.loans, emi.payments to agent_ro" in s
    assert "grant execute on function emi.request_callback(int, text) to agent_ro" in s
    assert "security definer" in s
    assert "grant insert" not in s and "grant update" not in s and "grant delete" not in s
    # data not in the Supabase-exposed public schema
    assert "create table public." not in s
