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

## After

To fill in after deploying: repeat the same console session and record the same five averages.
Also note any cut-offs (the agent replying to half an answer, or `interrupted: true` on agent
turns in `eval.events`) and any failed verification attempts.

## Next, if turn detection still dominates

Run `uv run python -m agent.worker console --log-level debug` and read the `eot prediction`
lines: `probability`, `unlikely_threshold` and `endpointing_delay` for each turn. If routine
complete answers score just under the threshold, try `AGENT_EOT_UNLIKELY_THRESHOLD` a little
lower, and measure cut-offs again.
