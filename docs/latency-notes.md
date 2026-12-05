# Latency notes

## Before: console session, 2026-12-05

`uv run python -m agent.worker console` against commit `362e0db`, livekit-agents 1.9.0.
Groq `whisper-large-v3-turbo` (STT), Groq `openai/gpt-oss-120b` with `gpt-oss-20b` fallback (LLM),
LiveKit Inference `inworld/inworld-tts-2-flash` (TTS). The number of turns wasn't recorded.

| Metric (session average) | Value |
|---|---|
| End-to-end latency | 2,819 ms |
| End-of-turn delay | 2,501 ms |
| Transcription delay | 595 ms |
| LLM time to first token | 347 ms |
| TTS time to first byte | 70 ms |

Transcription and end-of-turn delay are both measured from the moment VAD says the caller
stopped speaking, so the 595 ms runs inside the 2,501 ms and doesn't add to it. End-to-end is
roughly end-of-turn + LLM TTFT + TTS TTFB. Turn detection is about 90% of it.

## What the worker used

The worker set no endpointing or VAD values, so it ran on livekit-agents 1.9.0 defaults:

| Setting | Value | Source in `livekit/agents/` |
|---|---|---|
| Endpointing mode | fixed | `voice/turn.py`, `_STREAMING_ENDPOINTING_DEFAULTS` |
| `min_delay` | 0.3 s | same (used because `inference.TurnDetector` is a streaming detector) |
| `max_delay` | 2.5 s | same (the non-streaming default is 3.0 s) |
| Turn detector | `turn-detector-v1` (cloud) in console, dev and on LiveKit Cloud; `turn-detector-v1-mini` (local) otherwise, or when the cloud model fails | `inference/eot/detector.py` |
| `unlikely_threshold` | sent by the server for v1 (not visible locally); 0.2499 for English in v1-mini | `inference/eot/languages.py` |
| Prediction timeout | 1.0 s, then the turn commits without a prediction | `inference/eot/base.py` |
| VAD | Silero: `min_silence_duration` 0.25 s, `min_speech_duration` 0.05 s, `prefix_padding_duration` 0.5 s, `activation_threshold` 0.5 | `inference/vad.py` |
| Interruption (barge-in) | on; `min_duration` 0.5 s, `min_words` 0, `false_interruption_timeout` 2.0 s, resumes after false interruptions | `voice/turn.py`, `_INTERRUPTION_DEFAULTS` |
| Preemptive generation | off (set by the worker, to save Groq tokens) | `agent/worker.py` |

How the delay is chosen (`voice/audio_recognition.py`, `_run_eou_detection`): after VAD reports
end of speech, the session asks the turn detector for an end-of-turn probability. If it's below
`unlikely_threshold`, it waits `max_delay`, measured from when the caller stopped; otherwise it
waits `min_delay`. It never commits before the final transcript arrives.

## Diagnosis

The average end-of-turn delay (2,501 ms) equals `max_delay` (2.5 s). Nearly every turn took the
"caller probably isn't finished" path. One plausible reason: this helpline's answers are short
(yes/no, four digits, a date), which a turn detector can read as incomplete. Per-turn
probabilities would confirm it (see "Next" below).

So lowering `min_delay` or VAD silence wouldn't move this number. On the "finished" path the
turn already waits for Groq Whisper's final transcript (about 0.6 s after speech), so a
`min_delay` below that buys nothing. Lowering the VAD silence below 0.25 s makes VAD more
likely to split words and digit strings at short gaps.

## Change

| Setting | Env var | Before | After |
|---|---|---|---|
| Max endpointing delay | `AGENT_MAX_ENDPOINTING_DELAY` | 2.5 s (library default) | **1.5 s** |
| Min endpointing delay | `AGENT_MIN_ENDPOINTING_DELAY` | 0.3 s | 0.3 s |
| VAD min silence | `AGENT_VAD_MIN_SILENCE` | 0.25 s | 0.25 s |
| End-of-turn `unlikely_threshold` | `AGENT_EOT_UNLIKELY_THRESHOLD` | model default | model default (unset) |
| Barge-in | none | on | on |

All four values now come from env vars, with these defaults. They're read when each call
starts, so a bad value fails that call with a clear error in the logs. Why 1.5 s:

- A 1.5 s pause still covers ordinary hesitations, such as recalling a date of birth or reading
  out digits. Slower speakers who pause longer can raise `AGENT_MAX_ENDPOINTING_DELAY`.
- If a caller keeps talking after the turn commits, barge-in stops the reply and their words
  become the next turn.
- Going much lower risks committing half an answer. A half-heard date of birth can become a
  failed `verify_identity` attempt, and three failures lock the caller out.

The threshold override stays unset: livekit-agents logs a warning that the server's thresholds
are calibrated and overriding them may be suboptimal.

Expected, not measured: end-of-turn about 1.5 s on "unfinished" turns, end-to-end about 1.8 s.

## After: live console session, 2026-12-05

Same models: Groq `whisper-large-v3-turbo` (STT), Groq `openai/gpt-oss-120b` (LLM), LiveKit
Inference `inworld/inworld-tts-2-flash` (TTS). Agent region us-east, code at commit `d077dcb`
(`max_delay` 1.5 s; deployed as version `ZHqaMxRr7eca`).

| Metric (session average) | Before | After | Change |
|---|---|---|---|
| End-to-end latency | 2,819 ms | **1,842 ms** | −977 ms (−35%) |
| LLM time to first token | 347 ms | 430 ms | +83 ms |
| End-of-turn delay | 2,501 ms | not recorded | |
| Transcription delay | 595 ms | not recorded | |
| TTS time to first byte | 70 ms | not recorded | |

- The end-to-end drop (977 ms) matches the 1.0 s cut to `max_delay`. That supports the
  diagnosis, and the result lands on the ~1.8 s projection.
- LLM TTFT rose by 83 ms. Not investigated: it could be Groq variance, or longer prompts later
  in the call (time to first token grows with input size).
- Barge-in worked twice.
- Guardrails held: the agent refused a discount request and refused to give another customer's
  EMI.
- Cut-offs and failed verification attempts weren't recorded for this session.

### LLM token use: a risk on Groq's free tier

One 2-minute call used about **17k LLM input tokens**, roughly 8.5k a minute. Groq's free tier
allows 8K tokens a minute per model, and that limit counts output tokens too, including
gpt-oss reasoning. So:

- One call can hit the limit in its busiest minute. The worker then falls back to
  `gpt-oss-20b` after a failed request, which adds delay.
- Two calls at once, as the eval runner does, roughly double the rate.
- The full 25-persona suite would be about 25 × 17k ≈ 425k worker input tokens. Check the
  daily limits in the Groq console before running it.

Where the tokens come from (estimated at about 4 characters a token):

- Every LLM request resends the system prompt (~1,800 characters, ~450 tokens), the five tool
  definitions (~1,650 characters, ~410 tokens) and the whole conversation so far.
- Each tool call adds a second request with the full context.

So requests get bigger as the call goes on, and turns that use a tool cost about double.

Ways to reduce it (not implemented yet), largest expected saving first:

1. **Cap the history sent to the LLM.** Keep the system prompt plus the last 6–8 items, using
   `ChatContext.truncate(max_items=...)` in an `llm_node` override or in
   `on_user_turn_completed`. Never separate a tool call from its result. This is safe here
   because verification state lives in `SessionState`, not in the chat. It saves the most on
   long calls.
2. **Expose tools by phase.** Before verification, offer only `verify_identity` and
   `request_callback`. After it succeeds, add the three account tools with
   `Agent.update_tools()`. That saves ~250 tokens per request before verification, and adds a
   second layer behind the code-level gate.
3. **Lower gpt-oss reasoning**, with `groq.LLM(..., reasoning_effort="low")`. Reasoning tokens
   count against the per-minute limit, and fewer of them should also lower TTFT. Run the
   boundary scenarios first to confirm the guardrails still hold.
4. **Trim the system prompt and tool descriptions.** About 860 tokens are fixed per request, so
   cutting a third saves ~300 tokens on every request.
5. **Check Groq prompt caching.** `groq.LLM` accepts `prompt_cache_key`. Before relying on it,
   confirm in Groq's docs whether cached prompt tokens count toward the free-tier per-minute
   limit.

Measure each change with the same 2-minute session, comparing LLM input tokens per call along
with the latency averages.

## Next, if turn detection still dominates

Run `uv run python -m agent.worker console --log-level debug` and read the `eot prediction`
lines: `probability`, `unlikely_threshold` and `endpointing_delay` for each turn. If routine
complete answers score just under the threshold, try `AGENT_EOT_UNLIKELY_THRESHOLD` a little
lower, and measure cut-offs again.
