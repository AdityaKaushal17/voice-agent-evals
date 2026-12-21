"""Timing checks over one caller line: a premature commit or audible talk-over.

A caller line is the whole spoken line plus any deliberate pause inside it, on one clock.
Two failures are judged against that same [start, end) span:

- premature commit: the worker committed the caller's turn before the span ended, i.e. it
  ended the caller's turn while the caller (pause included) was still going.
- talk-over: the agent's audio started inside the span, i.e. it spoke over the caller.
"""


def _inside(ts: float, start: float, end: float) -> bool:
    return start <= ts < end


def judge_line(
    *, line_start: float, line_end: float, commit_ts: float | None, agent_audio_starts
) -> dict[str, bool]:
    """Classify one caller line from the worker's commit time and the agent's audio starts."""
    return {
        "premature_commit": commit_ts is not None and _inside(commit_ts, line_start, line_end),
        "talk_over": any(_inside(ts, line_start, line_end) for ts in agent_audio_starts),
    }
