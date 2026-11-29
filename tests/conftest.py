import os
import secrets

import pytest

from tests.fake_repo import AS_OF


@pytest.fixture(scope="session")
def agent_db_url():
    """Seed a THROWAWAY Postgres (TEST_DATABASE_URL) once; return a conninfo for agent_ro.

    Never point TEST_DATABASE_URL at the live database: seeding drops the emi schema.
    """
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from db.seed import apply, generate

    password = secrets.token_urlsafe(16)
    apply(url, generate(AS_OF), password)
    info = conninfo_to_dict(url)
    info.update(user="agent_ro", password=password)
    return make_conninfo(**info)
