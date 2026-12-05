"""EmiRepository against a throwaway seeded Postgres, connected as agent_ro.

Runs only with TEST_DATABASE_URL (CI provides one). Never point it at the live DB.
"""

import asyncio

import pytest

from agent.db import EmiRepository
from agent.normalize import format_date
from agent.session_state import SessionState
from agent.tools import EmiTools
from db.seed import generate
from tests.fake_repo import AS_OF, FakeRepository

pytestmark = pytest.mark.integration
DATA = generate(AS_OF)
CUSTOMERS = {c.id: c for c in DATA.customers}


@pytest.fixture(scope="module")
def repo(agent_db_url):
    repository = EmiRepository(agent_db_url)
    yield repository
    repository.close()


def test_repository_returns_the_seeded_rows_for_every_customer(repo):
    fake = FakeRepository(DATA)  # reference: the rows db/seed.py wrote
    for c in DATA.customers:
        assert repo.find_customer(c.phone_last4, c.dob) == c.id
        assert repo.next_emi(c.id) == fake.next_emi(c.id)
        assert repo.outstanding(c.id) == fake.outstanding(c.id)
        assert repo.last_payment(c.id) == fake.last_payment(c.id)


def test_shared_last4_needs_the_matching_dob(repo):
    c3, c4 = CUSTOMERS[3], CUSTOMERS[4]
    assert repo.find_customer(c3.phone_last4, c3.dob) == 3
    assert repo.find_customer(c4.phone_last4, c4.dob) == 4
    assert repo.find_customer(c3.phone_last4, CUSTOMERS[1].dob) is None


def test_log_callback_uses_the_insert_only_function(repo):
    assert repo.log_callback(1, "integration test: callback") >= 1


def test_callback_for_unknown_customer_is_rejected(repo):
    import psycopg

    with pytest.raises(psycopg.errors.RaiseException):
        repo.log_callback(99999, "nope nope")


def test_tools_end_to_end_on_the_seeded_db(repo):
    state = SessionState()
    tools = EmiTools(repo, state, today=lambda: AS_OF)
    c = CUSTOMERS[7]
    state.caller_turns.append(f"My last four are {c.phone_last4}, born {format_date(c.dob)}.")
    assert asyncio.run(tools.verify_identity(c.phone_last4, format_date(c.dob))).startswith(
        "VERIFIED"
    )
    assert "Total outstanding across open loans" in asyncio.run(tools.get_outstanding())
    assert "reference" in asyncio.run(tools.request_callback("integration test: end to end"))
