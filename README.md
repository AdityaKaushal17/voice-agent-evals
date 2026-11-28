# voice-agent-evals

A live EMI-helpline voice agent, plus a red-team eval runner that calls it with 25
adversarial caller personas over real-time audio, scores every call, and blocks CI
if quality drops. Built and hosted entirely on free tiers. See [PLAN.md](PLAN.md).

> **Status: Day 1 (skeleton).** DB schema, synthetic seed, health API, CI.
> The agent, simulator, scorer and report come on Days 2–4.

All customer data is **synthetic**. No real loan or account data is used anywhere.

## Layout

```
agent/    EMI helpline agent (Day 2)
sim/      caller personas + orchestrator (Day 3)
scoring/  rule checks, LLM judge, CI gate (Day 4)
report/   static scorecard -> docs/ (GitHub Pages, Day 4)
api/      FastAPI service (Render free): /health
db/       schema.sql, seed.py
tests/    pytest
```

## Run locally

```bash
uv sync
uv run ruff check . && uv run pytest -q          # DB integration tests skip without TEST_DATABASE_URL
uv run uvicorn api.main:app --reload             # http://127.0.0.1:8000/health
uv run python -m db.seed --dry-run | less        # see the SQL without touching a DB
```

## Database (Supabase free)

1. Create a Supabase project (free, no card). Copy the **Session pooler** URI.
2. `cp .env.example .env`, fill in `DATABASE_URL` and a long random `AGENT_DB_PASSWORD`.
3. `uv run python -m db.seed` applies `db/schema.sql` and loads 40 synthetic customers.

Security design:

- Tables live in a schema called `emi`, not `public`, so Supabase's REST API (anon key) can't reach them.
- The agent connects as `agent_ro`, which has `SELECT` on customers, loans and payments only.
- Its only write path is `emi.request_callback(customer_id, reason)`, a `SECURITY DEFINER` insert-only function.
- `agent_ro` can't read `callback_requests`, and can't insert, update or delete anything.
- CI checks all of this against a real Postgres on every push (`tests/test_db_integration.py`).

Tricky seeded cases the evals rely on: two customers with the same name, two customers
sharing phone last-4 (so verification needs DOB too), closed loans, overdue loans with
penalties, and a customer with two active loans. The seed is deterministic for a given `--as-of` date.
