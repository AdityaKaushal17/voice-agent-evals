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
