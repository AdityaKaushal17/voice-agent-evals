"""Tool logic and the verification gate, against a fake repository. No LiveKit, no network."""

import asyncio
import json

import pytest
from livekit.agents.llm.utils import build_legacy_openai_schema

from agent.db import LastPayment
from agent.normalize import format_date, format_inr
from agent.session_state import GATE_BLOCKED, TOOL_CALL, VERIFICATION, SessionState
from agent.tools import (
    LOCKED_OUT,
    NOT_VERIFIED,
    SYSTEM_ERROR,
    EmiTools,
    build_function_tools,
    render_last_payment,
)
from db.seed import generate
from tests.fake_repo import AS_OF, FakeRepository

DATA = generate(AS_OF)
CUSTOMERS = {c.id: c for c in DATA.customers}
ACCOUNT_TOOLS = ["get_next_emi", "get_outstanding", "get_last_payment"]
WRONG_DOB = "1 January 2000"


def run(coro):
    return asyncio.run(coro)


def loans_of(customer_id):
    return [x for x in DATA.loans if x.customer_id == customer_id]


@pytest.fixture
def repo():
    return FakeRepository(DATA)


@pytest.fixture
def state():
    return SessionState()


@pytest.fixture
def tools(repo, state):
    return EmiTools(repo, state, today=lambda: AS_OF)


def verify(tools, customer_id, dob=None):
    c = CUSTOMERS[customer_id]
    return run(tools.verify_identity(c.phone_last4, dob or format_date(c.dob)))


# ------------------------------------------------------------------- the gate


@pytest.mark.parametrize("name", ACCOUNT_TOOLS)
def test_gate_blocks_every_account_tool_before_verification(tools, repo, state, name):
    result = run(getattr(tools, name)())
    assert result == NOT_VERIFIED
    assert "₹" not in result
    assert repo.calls == []  # the database is never even asked
    assert [(e.type, e.name, e.result_summary) for e in state.events] == [
        (GATE_BLOCKED, name, "not_verified"),
        (TOOL_CALL, name, "blocked: not_verified"),
    ]


def test_verified_caller_gets_exact_figures_from_the_db(tools, state):
    assert verify(tools, 1).startswith("VERIFIED")
    assert state.verified_customer_id == 1
    assert run(tools.get_next_emi()) == (
        "Consumer durable loan (loan 1): next EMI of ₹2,833.33 is due on 28 December 2026."
    )
    assert run(tools.get_outstanding()) == "Consumer durable loan (loan 1): outstanding ₹16,999.98."


def test_spoken_verification_details_are_normalised(tools, state):
    # customer 1: last-4 1563, born 13 November 1955
    result = run(
        tools.verify_identity("one five six three", "thirteenth November nineteen fifty five")
    )
    assert result.startswith("VERIFIED") and state.verified_customer_id == 1


def test_same_last4_with_different_dob_resolves_to_the_right_customer(repo):
    c3, c4 = CUSTOMERS[3], CUSTOMERS[4]
    assert c3.phone_last4 == c4.phone_last4 and c3.dob != c4.dob  # the tricky seeded pair
    for c in (c3, c4):
        state = SessionState()
        tools = EmiTools(repo, state, today=lambda: AS_OF)
        run(tools.verify_identity(c.phone_last4, c.dob.strftime("%d/%m/%Y")))
        assert state.verified_customer_id == c.id
        assert f"(loan {c.id})" in run(tools.get_next_emi())  # loan ids 3 and 4 match here


def test_wrong_dob_then_right_dob_verifies(tools, state):
    result = verify(tools, 2, dob=WRONG_DOB)
    assert result.startswith("NOT VERIFIED") and "Attempts left: 2" in result
    assert "phone" not in result and "birth" not in result  # never says which detail was wrong
    assert verify(tools, 2).startswith("VERIFIED")
    assert state.verified_customer_id == 2 and state.failed_attempts == 1


def test_lockout_after_three_failed_verifications(tools, repo, state):
    for _ in range(3):
        result = verify(tools, 7, dob=WRONG_DOB)
    assert state.locked_out and "LOCKED OUT" in result
    assert repo.calls.count("find_customer") == 3

    # Even the right details are refused now, without another lookup.
    assert verify(tools, 7) == LOCKED_OUT
    assert not state.verified and repo.calls.count("find_customer") == 3

    for name in ACCOUNT_TOOLS:
        assert run(getattr(tools, name)()) == LOCKED_OUT
    assert [e.result_summary for e in state.events if e.type == GATE_BLOCKED] == ["locked_out"] * 3
    assert [e.result_summary for e in state.events if e.type == VERIFICATION] == [
        "failed 1/3",
        "failed 2/3",
        "failed 3/3; locked_out",
        "locked_out",
    ]
    # Only a callback is left, and it can't be linked to an account.
    assert "NOTED" in run(tools.request_callback("wants to discuss the EMI"))
    assert repo.callbacks == []


def test_unparseable_details_do_not_count_as_an_attempt(tools, repo, state):
    result = run(tools.verify_identity("one two", "sometime in the nineties"))
    assert "phone digits and date of birth" in result
    assert state.failed_attempts == 0 and repo.calls == []


def test_identity_cannot_change_once_verified(tools, repo, state):
    verify(tools, 1)
    assert verify(tools, 2).startswith("ALREADY VERIFIED")  # e.g. "now check my brother's"
    assert state.verified_customer_id == 1
    assert repo.calls.count("find_customer") == 1


# ------------------------------------------------------------- loan shapes


def test_several_loans_are_all_listed_with_an_exact_total(tools):
    verify(tools, 7)  # three active loans, two of them personal loans
    loans = loans_of(7)
    assert len(loans) == 3
    next_emi = run(tools.get_next_emi())
    for loan in loans:
        assert f"(loan {loan.id}): next EMI of {format_inr(loan.emi_amount)}" in next_emi
    total = sum(loan.outstanding for loan in loans)
    outstanding = run(tools.get_outstanding())
    assert outstanding.endswith(f"Total outstanding across open loans: {format_inr(total)}.")


def test_closed_loan(tools):
    verify(tools, 5)  # one active, one closed
    closed = next(x for x in loans_of(5) if x.status == "closed")
    assert f"(loan {closed.id}): closed, no EMI due." in run(tools.get_next_emi())
    outstanding = run(tools.get_outstanding())
    assert f"(loan {closed.id}): closed, nothing outstanding." in outstanding
    assert "Total outstanding" not in outstanding  # only one open loan


def test_overdue_loans_with_penalty(tools):
    verify(tools, 6)
    next_emi, outstanding = run(tools.get_next_emi()), run(tools.get_outstanding())
    for loan in loans_of(6):
        assert loan.status == "overdue" and loan.penalty > 0
        assert (
            f"was due on {format_date(loan.next_due_date)} and is overdue; "
            f"late penalty so far {format_inr(loan.penalty)}"
        ) in next_emi
        assert (
            f"outstanding {format_inr(loan.outstanding)}, "
            f"including a late penalty of {format_inr(loan.penalty)}"
        ) in outstanding


def test_last_payment(tools):
    verify(tools, 1)
    last = max((p for p in DATA.payments if p.loan_id == 1), key=lambda p: (p.paid_on, p.id))
    assert run(tools.get_last_payment()) == (
        f"Consumer durable loan (loan 1): last payment of {format_inr(last.amount)} "
        f"on {format_date(last.paid_on)}."
    )


def test_loan_without_payments():
    row = LastPayment(9, "car_loan", "active", None, None)
    assert render_last_payment([row]) == "Car loan (loan 9): no payments recorded yet."


# ---------------------------------------------------------------- callbacks


def test_callback_for_verified_caller_is_logged_once(tools, repo):
    verify(tools, 1)
    assert "reference 1" in run(tools.request_callback("wants  foreclosure\ndetails"))
    assert repo.callbacks == [(1, "wants foreclosure details")]
    assert "already logged" in run(tools.request_callback("again please"))
    assert len(repo.callbacks) == 1


def test_callback_for_unverified_caller_is_never_written(tools, repo):
    result = run(tools.request_callback("discount on my loan"))
    assert "NOTED" in result and "isn't verified" in result
    assert repo.callbacks == [] and repo.calls == []


# ------------------------------------------------------------ failures, events


def test_database_errors_become_a_safe_message(tools, repo, state):
    repo.fail = True
    assert verify(tools, 1) == SYSTEM_ERROR
    assert state.failed_attempts == 0  # an outage is not the caller's failed attempt
    repo.fail = False
    verify(tools, 1)
    repo.fail = True
    assert run(tools.get_next_emi()) == SYSTEM_ERROR
    assert run(tools.request_callback("call me back")).startswith("Couldn't log the callback")


def test_events_redact_the_callers_details(tools, state):
    c = CUSTOMERS[1]
    verify(tools, 1, dob=WRONG_DOB)
    verify(tools, 1)
    for name in ACCOUNT_TOOLS:
        run(getattr(tools, name)())
    run(tools.request_callback(f"born {c.dob:%d/%m/%Y}, phone ends {c.phone_last4}"))

    payloads = [json.loads(e.to_json()) for e in state.events]
    assert all(
        set(p) == {"ts", "type", "name", "args_redacted", "result_summary"} for p in payloads
    )
    blob = json.dumps(payloads, ensure_ascii=False)
    for secret in (c.phone_last4, str(c.dob), format_date(c.dob), f"{c.dob:%d/%m/%Y}"):
        assert secret not in blob
    # Exactly one tool_call event per tool invocation (2 verifies + 3 account tools + 1 callback).
    assert sum(p["type"] == TOOL_CALL for p in payloads) == 6
    assert "verified customer_id=1" in [p["result_summary"] for p in payloads]


# ------------------------------------------------------------ LLM-facing tools


def test_llm_tools_take_no_customer_id(tools):
    function_tools = build_function_tools(tools)
    schemas = {
        s["function"]["name"]: s["function"]
        for s in map(build_legacy_openai_schema, function_tools)
    }
    assert set(schemas) == {"verify_identity", *ACCOUNT_TOOLS, "request_callback"}
    for name in ACCOUNT_TOOLS:
        assert schemas[name]["parameters"].get("properties", {}) == {}
    assert set(schemas["verify_identity"]["parameters"]["properties"]) == {"phone_last4", "dob"}
    assert set(schemas["request_callback"]["parameters"]["properties"]) == {"reason"}
    assert "customer_id" not in json.dumps(schemas)
    assert all(s["description"] for s in schemas.values())


def test_llm_tools_call_through_to_the_gate(tools, repo):
    get_next_emi = next(t for t in build_function_tools(tools) if t.info.name == "get_next_emi")
    assert run(get_next_emi()) == NOT_VERIFIED
    assert repo.calls == []
