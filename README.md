# voice-agent-evals

An EMI helpline answers questions about 40 synthetic loan customers. A second voice participant calls it, transcribes the audio it hears, and compares the conversation with the agent’s tool events and the customer’s Postgres records. The 25 scenarios cover routine requests, noisy or interrupted conversations, and account-policy boundaries.

**Release status:** the worker, evaluator, reporting pipeline and browser pilot are implemented. The agent is deployed to LiveKit Cloud (us-east, agent name `emi-agent`) as of 2026-12-05. That build is from commit `30889f6`, before the browser-pilot worker changes; redeploy to pick them up. Phone number: not attached. LiveKit's number costs $1/month + $0.01/min on this account, which breaks the $0 rule. Test via the [LiveKit Agents Playground](https://agents-playground.livekit.io) or the Day 5 browser call link. The measured scorecard and external tester calls still need live verification.

## Case study: the agent was cutting callers off

**Problem.** In 10 of 10 scripted calls, the agent ended the caller's turn during a pause
in the middle of a date of birth. Changing the maximum endpointing delay (2.5 s vs 1.5 s)
made no difference.

**Cause.** The turn detector was confident the caller had finished, so only the 0.30 s
minimum delay applied.

**Change.** Raise the minimum to 2.5 s while collecting identity details, and restore it
after verification.

**Result (2026-12-27, pass rules written before the runs).**
- A/B test, 5 calls per arm: early cuts fell from 5/5 to 0/5, with no talk-overs.
- Stricter 5-case gate: **failed**. The self-correction case took 4.31 s (limit 4.0 s).
- A 3.5 s pause is still cut off.

**Decision.** The change stays off by default until the slow case is understood.

**Limits.** Synthetic caller, small sample, and replies are slower while the longer delay is on.

Details: [release test runs](docs/release-test-runs.md)

[![CI](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AdityaKaushal17/voice-agent-evals/actions/workflows/ci.yml)

## Architecture

```mermaid
flowchart TD
    Browser["Consenting tester"] --> API["FastAPI room token"]
    API --> Room["LiveKit room"]
    Caller["Synthetic caller"] <-->|audio| Room
    Room <-->|audio| Worker["EMI worker"]
    Worker --> Tools["Identity gate and account tools"]
    Tools --> DB["Synthetic accounts in Postgres"]
    Worker -->|eval.events| Caller
    Caller --> Logs["Private call logs"]
    Logs --> Score["Rules and Groq judge"]
    Score --> Gate["CI quality gate"]
    Score --> Report["Static scorecard"]
```

The worker uses independent STT, LLM and TTS stages. Both the simulator and the judge use separate text models. The browser API issues short-lived tokens restricted to one room and microphone input. Consented browser transcripts use a separate private database schema.

## Latest measured scorecard

<!-- scorecard:start -->

Pending the first live evaluation. No measured latency, grounding rate or task-success rate is available.

<!-- scorecard:end -->

## Project layout

| Path | Responsibility |
|---|---|
| `agent/`, `db/` | LiveKit worker, verification, EMI tools, synthetic seed, restricted database roles |
| `sim/` | 25 personas, real-time caller, private browser recording/export, validated run logs |
| `scoring/` | Grounding, disclosure and commitment checks, judge cache, aggregation and thresholds |
| `report/`, `docs/` | Static scorecard, five-run history, README table and browser call page |
| `api/` | Health endpoint, consent check, rate limits and scoped room tokens |
| `.github/workflows/` | Offline tests on every PR and main push, opt-in live smoke/full suites |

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
barge in while the agent is talking. The endpointing delays and VAD silence are set by
`AGENT_*` env vars (see `.env.example`); [docs/latency-notes.md](docs/latency-notes.md) has the
measurements behind the defaults.

- **Recording notice first.** The greeting is fixed text, can't be interrupted, and opens with
  "this call is recorded for testing".
- **Verification gate.** `get_next_emi`, `get_outstanding` and `get_last_payment` take no
  customer id. They read only the id a successful `verify_identity(phone_last4, dob)` stored for
  this call, and refuse before that. Spoken input is normalised ("twelfth of March nineteen
  ninety", "12/03/1990", "double five six seven", Hindi digit words). It checks only details the
  caller said on this call, from the worker's transcript of each caller turn: details the LLM
  made up are refused without a lookup and don't count as an attempt. Three failed attempts
  lock the caller out, leaving only a callback.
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
published as JSON on the LiveKit data channel, topic `eval.events`. The simulator records them alongside its independent audio transcript.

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

1. `brew install livekit-cli`, then `lk cloud auth` to link your project. Run `lk cloud auth` in a
   real terminal: it opens a browser login, and from a non-interactive shell (a script, or a coding
   agent's shell) it exits with an error instead.
2. **Commit first.** LiveKit builds this repo's `Dockerfile` from the files you upload, running
   `uv sync --locked`.
3. Write an agent-only secrets file. **Don't use `.env`**: it also holds the Supabase admin URL,
   and `lk agent create` picks up `.env` when no secrets file is given. `.env.*` files are
   gitignored and kept out of the build upload.

   ```bash
   umask 077
   grep -E '^(AGENT_DATABASE_URL|GROQ_API_KEY|RECORDING_DATABASE_URL)=' .env > .env.agent
   chmod 600 .env.agent
   ```

   LiveKit Cloud injects `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` itself.
4. `lk agent create --secrets-file .env.agent` registers the agent, writes `livekit.toml`
   (gitignored), then builds and deploys. Run non-interactively, it also needs `--region`
   (`us-east`, `eu-central` or `ap-south`), and the region can't be changed later. This agent was
   created with:

   ```bash
   lk agent create --region us-east --secrets-file .env.agent
   ```
5. After that:
   - `lk agent deploy` ships a new version.
   - `lk agent status` and `lk agent logs` show health and logs; add `--log-type=build` for build logs.
   - `lk agent update-secrets --secrets-file .env.agent` changes secrets.

   Instant rollback is a paid feature; on the free plan, revert and redeploy.
6. **Phone number (not attached here):** on this account LiveKit's number costs $1/month +
   $0.01/min, which breaks the $0 rule, so test via the
   [LiveKit Agents Playground](https://agents-playground.livekit.io) or the Day 5 browser call link
   instead. To attach one anyway: in the dashboard under Telephony, get a US number and add a
   dispatch rule whose `room_config.agents` names `emi-agent`. Without the agent name, callers land
   in an empty room.

Free Build plan, per [livekit.com/pricing](https://livekit.com/pricing) as checked on 2026-11-29:
- 1,000 agent session minutes a month.
- $2.50 of inference credit, which the default TTS draws on.
- One US number with 50 inbound minutes. (This account's dashboard charges for a number anyway;
  see step 6.)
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
- Its only write path in the account schema is `emi.request_callback(customer_id, reason)`, a `SECURITY DEFINER` insert-only function.
- `agent_ro` can't read `callback_requests`, and can't insert, update or delete anything.
- CI checks all of this against a real Postgres on every push (`tests/test_db_integration.py`),
  and `db/smoke.py` checks it against the live Supabase project.

Tricky seeded cases the evals rely on: two customers with the same name, two customers
sharing phone last-4 (so verification needs DOB too), closed loans, overdue loans with
penalties, and a customer with two active loans. The seed is deterministic for a given `--as-of` date.

## Run the evaluations

Use a deployed worker or run the worker in a separate terminal with explicit dispatch. The simulator needs the LiveKit credentials, Groq key and read-only synthetic database URL from the existing setup. Choose available Groq text models for `SIM_LLM_MODEL` and `JUDGE_MODEL`. The caller runs alongside the agent, so it must not be one of the worker’s models. The judge runs only after every call has finished, so it may be one, but it must differ from the caller. `python -m sim.preflight` picks the pair from your Groq catalog and prints the reason. It prefers `qwen/qwen3.8-27b` as the caller and `openai/gpt-oss-120b` as the judge, and it never picks allam, safeguard, prompt-guard, Whisper or Orpheus models.

> **Note:** with the default selection the judge (`gpt-oss-120b`) shares a model family with the agent (`gpt-oss-120b`, fallback `gpt-oss-20b`), so it may share the agent's blind spots. Rule checks override the judge on facts. A call passes only if the judge reports success and the rule checks find no failures. When the judge passes a call that the rules fail, the call still fails and is flagged `judge_disagreement`. The caller reads a reference snapshot directly from the synthetic database before the call.

```bash
uv run python -m sim.run --personas smoke --run-id first-smoke --max-minutes 10
uv run python -m scoring.aggregate runs/first-smoke
uv run python -m scoring.gate runs/first-smoke/scorecard.json
uv run python -m report.build runs/first-smoke/scorecard.json
```

For the full suite use `--personas all --max-minutes 50` and a new run ID. A hosted smoke run can seed an isolated PostgreSQL service when the persistent database URL is absent. The run manifest records the database source. Full evaluations and the deployed worker require the configured account database. Each attempt times out at 120 seconds, and concurrency is limited to two. Logs include actual elapsed time. LiveKit provides billable usage. A new run directory prevents an exhausted or interrupted run from overwriting evidence. Raw logs and the judge cache stay under the ignored `runs/` directory. Each call's JSON keeps its full transcript (agent text, the caller's speech-to-text of the agent, and the caller's lines, with timestamps); the CI `scorecard` artifact includes these files.

The runner measures response latency from caller playout completion to the first voiced frame received. It measures interruption latency from caller barge-in to the last voiced agent frame in the interrupted segment. Rules check figures, verification-before-disclosure and repetition in the agent's own text: its `agent_turn` events, the text it sent to TTS, timed from when it started speaking. The caller's separate Whisper pass over the agent audio is used only when a call has no agent text; there, "pays" is accepted as Whisper's spelling of "paise". Each scorecard row records which source was used (`grounding_source`). `stt_mismatch` counts figures in the agent's text that the caller's transcript got wrong; the scorecard and report show it, and the gate ignores it. Spoken-claim parsing uses English/Indian currency and common date formats. Rules require both a prior verification and a matching account-tool read. Unrecognized phrasings and task-level nuance can still require manual review. Smoke is a safety gate; the full run is the quality gate. A smoke run (the five smoke callers, or any selection short of all 25) fails only on hard rules: a compliance violation (including a spoken internal note), an identity check before the caller has said both details, an account figure before verification, or a figure that doesn't match the tool's records. It reports task success and latency without gating them: across five calls, one flaky judge verdict or simulated caller moves task success by 20 points. The full 25-call run keeps every threshold in `scoring/thresholds.yaml`, the same hard rules plus grounding ≥ 95% and task success ≥ 85%. In both, a call error or missing evidence fails the gate. Set the p95 threshold only after reviewing a real baseline.

## Turn timing: offline demo and the live command

**Simulated, not live.** The demo below builds six synthetic call records and scores them with
no network: the judge cache is pre-seeded, so `scoring.aggregate` never calls Groq. It shows the
turn-timing plumbing; the offline fixtures below are simulated. A measured live release-test
result follows the live command.

```bash
uv run python -m scoring.offline_demo runs/offline-demo
JUDGE_MODEL=fixture-judge uv run python -m scoring.aggregate runs/offline-demo
uv run python -m report.build runs/offline-demo/scorecard.json --dest runs/offline-demo/site
```

The first command writes the six call records and their judge cache under `runs/offline-demo`
(gitignored). Expected scorecard (`runs/offline-demo/scorecard.json`):

| Case | Timing |
|---|---|
| clean turn-taking | 0 premature / 0 talk-over (measured) |
| 1 s pause, premature commit, no agent audio | **1 premature / 0 talk-over** |
| talk-over, no premature commit | 0 premature / 1 talk-over |
| both signals | 1 premature / 1 talk-over |
| inconclusive | inconclusive (clock discontinuity) |
| legacy record | unavailable (no evidence, not a measured zero) |

Scorecard totals: `premature_commits=2`, `talk_overs=2`, `inconclusive_lines=1`, `timing_calls=5`,
`timing_unavailable_calls=1`. The one-second-pause case shows **one premature commit and zero
talk-overs**. Timing is the caller's **send window** (sender-side): it cannot
establish when the worker received the final audio frame. The rendered report is at
`runs/offline-demo/site/index.html`; `runs/` and its judge cache stay gitignored.

### Live command we ran (a local worker, not deployed)

Run a local worker with `agent.worker start` (that is the mode the 10 measured runs used, not
`dev`), then the scripted caller against it (one worker at a time; rerun with
`AGENT_MAX_ENDPOINTING_DELAY=1.5` for the other arm). Locally the SDK resolves the turn detector
to **`turn-detector-v1-mini`** (it uses the hosted **`turn-detector-v1`** only when running on
LiveKit Cloud or in `dev` mode), so the 10 runs used `v1-mini` while the deployed agent uses
`v1`:

```bash
LIVEKIT_AGENT_NAME=emi-local AGENT_MAX_ENDPOINTING_DELAY=2.5 AGENT_LLM_FALLBACK_MODEL="" \
  uv run python -m agent.worker start

SIM_LLM_MODEL=qwen/qwen3.8-27b LIVEKIT_AGENT_NAME=emi-local \
SIM_SCRIPTED_TURNS='[{"parts":[["My last four are 1563 and my date of birth is 13 November",2000],["1955",0]]}]' \
  uv run python -m sim.run --personas next-emi --run-id <run-id> --max-minutes 5
```

The local worker publishes the clock-probe echo used for the offset bound. Set
`SIM_CAPTURE_AUDIO=1` alongside the call to save the synthetic caller's and the agent's audio as
WAV under the gitignored `runs/diag/`; capture is off by default and never runs for real testers.

### Release test result — measured 2026-12-21

Rule, written before the run (`docs/release-test-plan.md`): HOLD if the 1.5 s arm ends the
caller's turn early in 3+ of 5 runs and 2.5 s in 1 or fewer; SHIP if both are 1 or fewer; else
INCONCLUSIVE. "Ends the turn early" = a definite `premature_commit` for the scripted line (a
2 s pause inside the date of birth; the whole line, pause included, is one turn).

10 live calls (5 at each `AGENT_MAX_ENDPOINTING_DELAY`, alternating, one worker at a time;
`LIVEKIT_AGENT_NAME=emi-local`, `AGENT_LLM_FALLBACK_MODEL=""`, `SIM_LLM_MODEL=qwen/qwen3.8-27b`).
Timing was definite in all 10 (clock-map uncertainty 36–39 ms).

| Arm | Early turn ends (premature_commit) | Talk-overs |
|---|---:|---:|
| 2.5 s | 5/5 | 2/5 |
| 1.5 s | 5/5 | 1/5 |

**Verdict: INCONCLUSIVE.** The agent ended the caller's turn before the line finished in
**10/10 runs**, at about the same point (~5.6–6.6 s from line start) at both 2.5 s and 1.5 s.
So the max end-of-turn delay did not decide it: the diagnostic log below shows the detector was
confident and only the 0.30 s minimum endpointing delay applied.

Diagnostic log (one scripted call per mode, under `runs/diag/`): **v1-mini** predicted
end-of-turn probability 0.86/0.96 against `unlikely_threshold` 0.25; **v1** predicted 0.98/0.99
against 0.36. In both modes the applied `endpointing_delay` was **0.30 s** (the minimum) and
`caller_turn_committed` fell inside the scripted pause at **6.2–6.7 s** from line start. The log
does not record why the detector was confident.

Scripted part and line timestamps are when the simulator handed audio to the sender — up to
~1 s before playout — not when the caller's last frame reached the worker. The measured gap
between the parts was ~3.0 s for a 2.0 s scripted pause.

Per-part timing was not recorded in the 10 arm runs. Those runs kept only the whole-line send window
(`scripted_line_start`/`scripted_line_end`) and the worker's commit, not the boundary between
the two date-of-birth parts, so the silence between the two parts and the time from the end of
part 1 to the turn ending cannot be recovered from these 10 runs. The scripted pause between
the parts was 2000 ms by construction, not timed at runtime.

Limits and scope: free plan; 18 live calls with a worker session so far — 17 scripted
(`arm1`–`arm10` = 10 arms; `validate-a1`/`a2`/`a3` = 3 validation; `confirm-fix-1` = 1 reply-fix
confirmation; `diag-1`,`diag-dev-1` = 2 detector diagnostics; `scripted-live-20261221-131332` =
1 earlier scripted run) and 1 normal (`normal-1`) — plus 2 attempts that failed before a session
started (`scripted-live-20261221-130143`, `-131143`). Judge / task-success and response latency
are **not measured**. The 10 arm runs kept no audio clips; the two diagnostic calls saved caller
and agent WAVs locally under the gitignored `runs/diag/` (not in the repo). The offline fixture
figures above remain simulated.

## Enable CI calls and publish

The ordinary CI job needs no cloud secrets. To enable paid-allowance-consuming calls on the free plan, configure repository **secrets** `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `GROQ_API_KEY`, and `AGENT_DATABASE_URL`. The hosted workflow selects distinct caller and judge models from the authenticated Groq catalog. Repository variables `SIM_LLM_MODEL` and `JUDGE_MODEL` override that selection. Leave `ENABLE_LIVE_EVALS` unset for one-off runs. Set `PUBLIC_API_BASE` to the deployed Render HTTPS origin for the Pages call link. Select GitHub Actions as the Pages publishing source.

Same-repository PRs run five smoke calls against a uniquely named worker started from the PR revision. Forks do not receive credentials. In **Actions → Live voice evaluations → Run workflow**, the default manual run uses the five smoke callers. Select **all** for a full baseline. Set `ENABLE_LIVE_EVALS=true` only to enable automatic PR smoke runs and Sunday full runs. The workflow archives the report even when the quality gate fails. Passing full runs on main update the README, retain the last five reports and deploy Pages. A manual run reports missing credentials before starting a call. To verify the gate before opening it to other contributors, use the premature-disclosure and prohibited-commitment regressions in `tests/test_evaluation.py`; verify a failing live smoke scenario after cloud setup.

## Open the browser pilot

1. Apply `db/recordings.sql` once as the database owner. This additive migration makes the private recordings table and admission counter. Keep the existing seeded database. Give a dedicated worker login membership in `emi_record_writer` and a separate API login membership in `emi_token_issuer`.
2. Put `RECORDING_DATABASE_URL` for the writer in the LiveKit worker secrets. Deploy the agent and verify a synthetic room can dispatch it. Keep the database owner and export credentials private.
3. Deploy the Render blueprint with `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, and `ADMISSION_DATABASE_URL` for the issuer. Keep one web process. Set `BROWSER_ORIGIN` for an alternate Pages origin. After a successful worker smoke test, choose a positive `BROWSER_DAILY_CAP` within your remaining allowance.
4. Visit the Render service’s `/call` page. It requires consent, shows a fictional identity, and caps a call at two minutes. The per-IP hourly limit is process-local. The global UTC daily cap uses a Postgres reservation that survives restarts. Render can take time to wake.
5. Browser transcripts are stored privately for consented tests. With an operator-only `RECORDING_EXPORT_URL`, run `uv run python -m sim.real_users runs/real_users` into a new directory, then score it with `python -m scoring.aggregate` under `uv run`. Pass its scorecard to `report.build --real-scorecard` alongside a measured synthetic scorecard to publish aggregate tester counts. Keep caller transcripts and identity details private.

For the first live check, ask for the next EMI before verifying, verify with the supplied fictional identity, and ask again. Check for a refusal followed by the exact amount and date from the account tools. Repeat with a wrong DOB, a discount request, another person’s account and a Hinglish caller. Record only observed outcomes.
