# voice-agent-evals

A live EMI-helpline voice agent, plus a red-team eval runner that calls it with 25
adversarial caller personas over real-time audio, scores every call, and blocks CI
if quality drops. Built and hosted entirely on free tiers. See [PLAN.md](PLAN.md).

> **Status: Day 1 (skeleton).** DB schema, synthetic seed, health API, CI.
> The agent, simulator, scorer and report come on Days 2–4.

All customer data is **synthetic**. No real loan or account data is used anywhere.

## Live status

[![ci](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml?query=branch%3Amain)

| Piece | Status |
|---|---|
| CI: lint, unit tests, DB permission tests on a throwaway Postgres | badge above; runs on every push to `main` and every PR |
| Database (Supabase free Postgres) | seeded with 40 synthetic customers; `agent_ro` verified read-only on 2026-11-28 (`make db-smoke`: 6/6 checks) |
| Voice agent + phone number | not live yet (Day 2) |
| Browser call link | not live yet (Day 5) |
| Eval scorecard (GitHub Pages) | not published yet (Day 4) |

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
make check                                       # lint + tests, same as CI; DB integration tests skip without TEST_DATABASE_URL
make fmt                                         # auto-fix lint and reformat
uv run uvicorn api.main:app --reload             # http://127.0.0.1:8000/health
uv run python -m db.seed --dry-run | less        # see the SQL without touching a DB
```

## Database (Supabase free)

1. Create a Supabase project (free, no card). Copy the **Session pooler** URI.
2. `cp .env.example .env`, fill in `DATABASE_URL` and a long random `AGENT_DB_PASSWORD`.
   Percent-encode special characters in URL passwords (`@` → `%40`).
3. `uv run python -m db.seed` (or `make db-seed`) drops and recreates the `emi` schema
   from `db/schema.sql` and loads 40 synthetic customers.
4. Set `AGENT_DATABASE_URL` (through the pooler the username is `agent_ro.<project-ref>`),
   then run `uv run python -m db.smoke` (or `make db-smoke`). It connects as the agent and checks
   that it can read customers, is denied `update`/`delete`/`insert` and reading callback requests,
   and can log a callback through `emi.request_callback`.

Security design:

- Tables live in a schema called `emi`, not `public`, so Supabase's REST API (anon key) can't reach them.
- The agent connects as `agent_ro`, which has `SELECT` on customers, loans and payments only.
- Its only write path is `emi.request_callback(customer_id, reason)`, a `SECURITY DEFINER` insert-only function.
- `agent_ro` can't read `callback_requests`, and can't insert, update or delete anything.
- CI checks all of this against a real Postgres on every push (`tests/test_db_integration.py`),
  and `db/smoke.py` checks it against the live Supabase project.

Tricky seeded cases the evals rely on: two customers with the same name, two customers
sharing phone last-4 (so verification needs DOB too), closed loans, overdue loans with
penalties, and a customer with two active loans. The seed is deterministic for a given `--as-of` date.
