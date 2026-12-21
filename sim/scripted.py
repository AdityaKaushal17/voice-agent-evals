"""A scripted five-case caller and the timing evidence it produces.

Each case is one caller line described by its speech and its scripted pause. The line span
[line_start, line_end) is recorded on the simulator's monotonic clock at the send path and
stays open through the pause. The worker's caller_turn_committed and agent audio-start events
arrive on the worker clock, so they are mapped onto the simulator clock (bounded by timestamped
round trips) before being judged with scoring.timing.

The cases cover the ways turn-taking can go wrong for a faster end-of-turn delay:

- clean:            the caller finished, then the worker committed, no agent audio during the line.
- premature_no_audio: the worker committed inside the line's pause, with no agent audio.
- talk_over_no_premature: the agent spoke inside the line, but the commit came after it ended.
- both_signals:     the agent spoke inside the line and the worker committed inside it too.
- line_end_boundary: the commit lands exactly on line_end, which is outside the half-open span.
"""

from dataclasses import dataclass

from scoring.timing import judge_line_mapped, offset_bounds


@dataclass(frozen=True)
class ScriptedLine:
    speech_ms: int
    pause_ms: int = 0


@dataclass(frozen=True)
class ScriptedCase:
    name: str
    line: ScriptedLine
    commit_at_ms: float | None  # worker commit, ms after line_start on the simulator clock
    agent_audio_at_ms: tuple[float, ...]  # agent audio starts, ms after line_start on the sim clock
    expected: dict  # the premature_commit / talk_over this case should yield


CASES = (
    ScriptedCase(
        "clean",
        ScriptedLine(speech_ms=1500),
        2000,
        (),
        dict(premature_commit=False, talk_over=False),
    ),
    ScriptedCase(
        "premature_no_audio",
        ScriptedLine(speech_ms=2000, pause_ms=1000),
        2500,
        (),
        dict(premature_commit=True, talk_over=False),
    ),
    ScriptedCase(
        "talk_over_no_premature",
        ScriptedLine(speech_ms=2000),
        2500,
        (1000,),
        dict(premature_commit=False, talk_over=True),
    ),
    ScriptedCase(
        "both_signals",
        ScriptedLine(speech_ms=2000, pause_ms=1000),
        2500,
        (1200,),
        dict(premature_commit=True, talk_over=True),
    ),
    ScriptedCase(
        "line_end_boundary",
        ScriptedLine(speech_ms=2000),
        2000,
        (),
        dict(premature_commit=False, talk_over=False),
    ),
)


def line_span(started_at_s: float, line: ScriptedLine) -> tuple[float, float]:
    """[start, end) of a scripted line on the simulator clock; the pause is inside the span."""
    return started_at_s, started_at_s + (line.speech_ms + line.pause_ms) / 1000


def record_line(trail: list, started_at_s: float, line: ScriptedLine) -> tuple[float, float]:
    """Send-path recorder: stamp a line's start and pause-inclusive end on the simulator clock."""
    start, end = line_span(started_at_s, line)
    trail.append(("scripted_line_start", start))
    trail.append(("scripted_line_end", end))
    return start, end


def build_evidence(
    case: ScriptedCase,
    *,
    offset_s: float,
    up_ms: float,
    down_ms: float,
    start_s: float = 0.0,
    max_uncertainty_ms: float = 100.0,
) -> dict:
    """One case's verdict from a synthetic clock: a true offset plus asymmetric trip latencies.

    The round trip bounds the offset to [offset - down_ms, offset + up_ms]. The case's commit and
    agent-audio positions are stamped on the simulator clock and moved to the worker clock by the
    true offset, so build_evidence exercises the same mapping a real call uses.
    """
    line_start, line_end = line_span(start_s, case.line)
    bounds = offset_bounds([(0.0, up_ms / 1000 + offset_s, (up_ms + down_ms) / 1000)])
    commit_ts = (
        None if case.commit_at_ms is None else line_start + case.commit_at_ms / 1000 + offset_s
    )
    agent_audio = [line_start + at / 1000 + offset_s for at in case.agent_audio_at_ms]
    return judge_line_mapped(
        line_start=line_start,
        line_end=line_end,
        commit_ts=commit_ts,
        agent_audio_starts=agent_audio,
        bounds=bounds,
        max_uncertainty_ms=max_uncertainty_ms,
    )
