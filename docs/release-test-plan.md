# Release test plan: end-of-turn delay (2.5 s vs 1.5 s)

**Written before any run.** Changing the maximum end-of-turn (endpointing) delay from 2.5 s to
1.5 s could make the worker end the caller's turn early. A turn ends early when the worker
commits the caller's turn (`caller_turn_committed`, a timestamp-only event) **before the caller's
whole line, pause included, has finished**. Each scripted line is one turn that spans its speech
and its scripted pause.

## Run protocol

- 5 calls per delay setting: `AGENT_MAX_ENDPOINTING_DELAY` = `2.5` then `1.5`, alternating
  (2.5, 1.5, 2.5, 1.5, ...).
- Each call uses a scripted caller line in which the date of birth is split by a **2 s pause**;
  the whole line (speech + pause) is a single turn.
- `AGENT_LLM_FALLBACK_MODEL=""` (fallback off), `LIVEKIT_AGENT_NAME=emi-local`,
  `SIM_LLM_MODEL=qwen/qwen3.8-27b`.
- One worker at a time.
- A run "ends the turn early" when its line's timing evidence is `premature_commit = True`
  (definite). Inconclusive timing lines are not counted as early and are reported separately.

## Decision rule

Let `E2.5` = number of the five 2.5 s runs that end the turn early, `E1.5` = the same for 1.5 s.

- **HOLD** if `E1.5 >= 3` and `E2.5 <= 1`.
- **SHIP** if `E1.5 <= 1` and `E2.5 <= 1`.
- **INCONCLUSIVE** otherwise.

If too many lines are inconclusive to decide, the outcome is INCONCLUSIVE.

## Identity-window min-delay (Option A) — pass rule (written before any run)

`AGENT_IDENTITY_MIN_DELAY` sets the endpointing minimum used while the caller is giving identity
details; `0` turns the window off. Both arms run the same code and the shipped defaults (min
0.3 s, max 1.5 s); they differ only by this setting. When the window is on, the raised delay
applies to **every turn before verification succeeds**, and the configured values are restored
when `verify_identity` succeeds (or the call ends).

Start each arm in `dev` mode (the deployed `v1` detector):

```bash
# current
LIVEKIT_AGENT_NAME=emi-local AGENT_IDENTITY_MIN_DELAY=0 AGENT_MAX_ENDPOINTING_DELAY=1.5 \
  AGENT_LLM_FALLBACK_MODEL="" uv run python -m agent.worker dev
# fixed
LIVEKIT_AGENT_NAME=emi-local AGENT_IDENTITY_MIN_DELAY=2.5 AGENT_MAX_ENDPOINTING_DELAY=1.5 \
  AGENT_LLM_FALLBACK_MODEL="" uv run python -m agent.worker dev
```

Run 5 current + 5 fixed scripted calls, interleaved, plus one call with a 3.5 s pause. The 3.5 s
call is expected to end the turn early; report it as the limit, not part of the rule.

Rule (plain words):
- The test is valid only if the current arm shows **at least 4 of 5** early turn ends. Otherwise it
  shows nothing.
- **PASS:** the fixed arm has **at most 1 of 5** early turn ends, **0 of 5** talk-overs, **and** a
  `caller_turn_committed` seen after the line end in **every** call. If the scorer says "not
  early" only because no commit was seen, that is **not** a pass.
- **FAIL:** 3 or more of 5 early turn ends. Anything else: **INCONCLUSIVE**.

Reported, not gated: seconds from line end to commit in the fixed arm, and whether
`verify_identity` received the full date of birth (read from the eval events).

### Default after a PASS

If the fixed arm passes, set the shipped default `identity_min_delay` to the fixed value (e.g.
2.5 s) in `Settings` so the identity window is on by default, keep `AGENT_IDENTITY_MIN_DELAY=0`
as the opt-out, update `.env.example`, and document the ~2.2 s slower identity-window reply. If
the result is INCONCLUSIVE or FAIL, keep the default at 0.

## Turn-cut gate — written before any run

The A/B rule above compares two settings and cannot catch a fault both arms share. This gate is
absolute: it fails on any early cut, any talk-over, any line without a definite verdict, any
planned call missing, any missing value, or a delay above the ceiling set here **per line**.

The cases, their exact script text, their pause lengths and their ceilings live in one data file,
`scoring/turncut_cases.yaml`. The table below is that file, so the plan and the run read the same
source. The worker runs in **`dev` mode** (hosted turn-detector-v1, the detector the deployed
agent uses), with `AGENT_IDENTITY_MIN_DELAY=2.5`.

| Case | Script text (exact) | Pause inside the line | Ceiling: seconds from line end to commit | Gated |
|---|---|---:|---:|---|
| `dob_pause_2s` | "My date of birth is 13 November" ... "1955" | 2.0 s | **4.0 s** | yes |
| `loan_last_four_pause` | "My last four digits are" ... "1563" | 2.0 s | **4.0 s** | yes |
| `self_correction` | "My date of birth is 13 November" ... "1956, sorry, 1955" | 2.0 s | **4.0 s** | yes |
| `post_verify_short_answer` line 1 | "My last four are 1563 and my date of birth is 13 November 1955" | none | **4.0 s** | yes |
| `post_verify_short_answer` line 2 | "Yes, that is correct" | none | **2.0 s** | yes |
| `pause_3_5s` | "My date of birth is 13 November" ... "1955" | 3.5 s | reported only | **no** |

**Why these ceilings.** With the identity window on, `identity_endpointing()` sets the endpointing
minimum (and maximum) to 2.5 s, so a commit cannot land before 2.5 s after the line ends
(`agent/endpointing.py`, `agent/worker.py`). The 4.0 s ceiling leaves 1.5 s of headroom for
detector confirmation and scheduling. In `post_verify_short_answer` line 1 runs *before*
verification, so its ceiling is 4.0 s; `verify_identity` succeeds during that line, and after it
succeeds the delays are restored to the shipped 0.3 s / 1.5 s, so line 2 must commit inside
2.0 s — just under the 2.5 s window minimum, which is what proves the restore happened.
`pause_3_5s` is the known limit: a longer pause than the window allows for, reported and not
gated.

**Per line.** Each scripted line is measured on its own and has its own ceiling: the delay is
the seconds from that line's end to the first worker commit at or after it, so a later line's
commit cannot stand in for a missing one. In a two-line case this matters: line 1 can run with
the identity window on (4.0 s) while line 2 runs after the restore (2.0 s). The clock-map uncertainty in the 10 measured runs was 36–39 ms, which does
not eat into the headroom.

**Run.** One command, live, worker in `dev` mode, five calls (one per case):

```bash
AGENT_IDENTITY_MIN_DELAY=2.5 uv run python -m sim.turncut --run-id <run-id>
```

It writes `docs/turncut-results.json` and `docs/turncut-results.md`. CI tests the scoring on
fixtures only, with no keys, and never makes a call.
