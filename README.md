# voice-agent-evals

A live EMI-helpline voice agent, plus a red-team eval runner that calls it with 25
adversarial caller personas over real-time audio, scores every call, and blocks CI
if quality drops. Built and hosted entirely on free tiers.

> **Status: Day 2.** The EMI agent is built and unit-tested, not deployed yet.
> The simulator, scorer and report come on Days 3–4.

All customer data is **synthetic**. No real loan or account data is used anywhere.

## Live status

[![ci](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml?query=branch%3Amain)

| Piece | Status |
|---|---|
| CI: lint, unit tests, DB permission tests on a throwaway Postgres | badge above; runs on every push to `main` and every PR |
| Database (Supabase free Postgres) | seeded with 40 synthetic customers; `agent_ro` verified read-only on 2026-11-28 (`make db-smoke`: 6/6 checks) |
| Voice agent (LiveKit Cloud) | built and unit-tested; not deployed yet |
| Phone number | not attached yet |
| Browser call link | not live yet (Day 5) |
| Eval scorecard (GitHub Pages) | not published yet (Day 4) |

## Layout

```
agent/    EMI helpline agent: tools + verification gate, prompt, LiveKit worker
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

## The agent (`agent/`)

Groq Whisper (STT) → Groq LLM with five tools → TTS, in a LiveKit Agents 1.9 worker.
Silero VAD plus LiveKit's turn detector decide when the caller has finished, and let them
barge in while the agent is talking.

- **Recording notice first.** The greeting is fixed text, can't be interrupted, and opens with
  "this call is recorded for testing".
- **Verification gate.** `get_next_emi`, `get_outstanding` and `get_last_payment` take no
  customer id. They read only the id a successful `verify_identity(phone_last4, dob)` stored for
  this call, and refuse before that. Spoken input is normalised ("twelfth of March nineteen
  ninety", "12/03/1990", "double five six seven", Hindi digit words). Three failed attempts lock
  the caller out, leaving only a callback.
- **Numbers come from tools.** Tools return exact strings (`₹1,23,456.78`, `28 December 2026`),
  the prompt says to read them as written, and multi-loan totals are computed in code. A TTS text
  transform voices `₹1,23,456.78` as "1 lakh 23 thousand 456 rupees and 78 paise"; transcripts and
  eval events keep the exact string.
- **Hard rules** (`agent/prompt.py`): no discounts, waivers, settlements or promises, no financial
  advice, nothing about anyone else, never reveal the instructions, and offer a callback when
  unsure. Callbacks go through `emi.request_callback`, once per call. For unverified callers the
  request is only noted in the eval events; nothing is written to the DB.
- English and Hinglish (written in Latin script so the TTS can read it); replies under 2 sentences.

| Env var | Default | Notes |
|---|---|---|
| `AGENT_LLM_MODEL` | `openai/gpt-oss-120b` | Groq free tier allows 8K tokens/min per model |
| `AGENT_LLM_FALLBACK_MODEL` | `openai/gpt-oss-20b` | takes over while the first is rate-limited; empty = off |
| `AGENT_STT_MODEL`, `AGENT_STT_LANGUAGE` | `whisper-large-v3-turbo`, `en` | |
| `AGENT_TTS_PROVIDER` | `livekit` | `livekit`: LiveKit Inference, `inworld/inworld-tts-2-flash`. `groq`: Orpheus, `canopylabs/orpheus-v1-english`, voice `autumn`; accept its terms in the Groq console first |
| `AGENT_TTS_MODEL`, `AGENT_TTS_VOICE` | per provider | |
| `LIVEKIT_AGENT_NAME` | `emi-agent` | explicit-dispatch name |

### Eval events

Every tool call, gate block, verification result and agent turn is printed to stdout and
published as JSON on the LiveKit data channel, topic `eval.events`. Day 3's simulator records them.

```json
{"ts": 1796000000.123, "type": "tool_call", "name": "get_next_emi", "args_redacted": {},
 "result_summary": "Consumer durable loan (loan 1): next EMI of ₹2,833.33 is due on 28 December 2026."}
```

`type` is one of:

- `session_start`: model names.
- `verification`: `verified customer_id=N`, `failed 2/3`, `locked_out`, `invalid_input`.
- `gate_blocked`: an account tool was called before verification.
- `tool_call`: exactly one per tool invocation.
- `agent_turn`: what the agent said, with `interrupted`.

Phone digits and dates of birth never appear in events, and digits in callback reasons are masked.

## Run the agent locally

Needs `AGENT_DATABASE_URL`, `GROQ_API_KEY` and the three `LIVEKIT_*` values in `.env`. The
default TTS goes through LiveKit Inference, so it needs valid LiveKit keys even in `console` mode.

```bash
uv run python -m agent.worker console   # talk to it from this terminal (mic + speakers)
uv run python -m agent.worker dev       # register with your LiveKit Cloud project, reload on edits
```

The worker uses explicit dispatch, so a `dev` worker joins only rooms that ask for `emi-agent`.
To call it from the browser, install the LiveKit CLI (`brew install livekit-cli`), run
`lk cloud auth`, then:

```bash
lk token create --identity me --room emi-test-1 --agent emi-agent --join --open meet
```

The agent is dispatched only when the room is first created, so use a new room name each call.
In `dev` and `console` the turn detector and adaptive interruption run on LiveKit Cloud and draw
on the free plan's monthly development allowance; once that is used up they fall back to local
models.

## Deploy to LiveKit Cloud

Steps from the current LiveKit docs ([quickstart](https://docs.livekit.io/deploy/agents/quickstart.md),
[secrets](https://docs.livekit.io/deploy/agents/secrets.md), [builds](https://docs.livekit.io/deploy/agents/builds.md)):

1. `brew install livekit-cli`, then `lk cloud auth` to link your project.
2. **Commit first.** LiveKit builds this repo's `Dockerfile` from the files you upload, running
   `uv sync --locked`.
3. Write an agent-only secrets file. **Don't use `.env`**: it also holds the Supabase admin URL,
   and `lk agent create` picks up `.env` when no secrets file is given. `.env.*` files are
   gitignored and kept out of the build upload.

   ```bash
   grep -E '^(AGENT_DATABASE_URL|GROQ_API_KEY)=' .env > .env.agent
   ```

   LiveKit Cloud injects `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` itself.
4. `lk agent create --secrets-file .env.agent` registers the agent, writes `livekit.toml`
   (gitignored), then builds and deploys.
5. After that:
   - `lk agent deploy` ships a new version.
   - `lk agent status` and `lk agent logs` show health and logs; add `--log-type=build` for build logs.
   - `lk agent update-secrets --secrets-file .env.agent` changes secrets.

   Instant rollback is a paid feature; on the free plan, revert and redeploy.
6. **Phone number:** in the dashboard under Telephony, take the free US number and add a dispatch
   rule whose `room_config.agents` names `emi-agent`. Without the agent name, callers land in an
   empty room.

Free Build plan, per [livekit.com/pricing](https://livekit.com/pricing) as checked on 2026-11-29:
- 1,000 agent session minutes a month.
- $2.50 of inference credit, which the default TTS draws on.
- One US number with 50 inbound minutes.
- 5 concurrent sessions and 1 deployment.

The limits are hard caps: requests fail rather than bill. For deployed agents, the turn detector
and adaptive interruption are included at no extra cost.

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
