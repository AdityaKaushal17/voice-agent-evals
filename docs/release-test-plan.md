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
