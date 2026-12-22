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

import asyncio
import json
from dataclasses import dataclass

from livekit import rtc

from scoring.timing import judge_line, judge_line_mapped, offset_bounds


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


def record_span(trail: list, start: float, end: float) -> tuple[float, float]:
    """Stamp a measured [start, end) span on the trail under the scripted_line_* keys."""
    trail.append(("scripted_line_start", start))
    trail.append(("scripted_line_end", end))
    return start, end


def record_line(trail: list, started_at_s: float, line: ScriptedLine) -> tuple[float, float]:
    """Nominal send-path recorder: stamp a line's start and pause-inclusive end."""
    start, end = line_span(started_at_s, line)
    return record_span(trail, start, end)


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


# --------------------------------------------------- live scripted caller mode


def silence_frames(milliseconds: int, *, sample_rate: int = 16000, frame_ms: int = 20):
    """Yield silent audio frames totalling `milliseconds`, for a scripted pause."""
    per_frame = sample_rate * frame_ms // 1000
    remaining = sample_rate * milliseconds // 1000
    while remaining > 0:
        count = min(per_frame, remaining)
        remaining -= count
        yield rtc.AudioFrame(bytes(count * 2), sample_rate, 1, count)


@dataclass(frozen=True)
class ScriptedTurn:
    parts: tuple[tuple[str, int], ...]  # (text to speak, pause_ms of silence after it)


@dataclass(frozen=True)
class Probe:
    """One clock round trip: caller send/receive (wall and monotonic) plus the worker's times."""

    send_wall: float
    send_mono: float
    recv_wall: float
    recv_mono: float
    worker_recv: float
    worker_send: float
    tolerance: float = 0.05

    @property
    def continuous(self) -> bool:
        """The wall clock did not jump mid-probe (wall RTT matches monotonic RTT)."""
        wall_rtt = self.recv_wall - self.send_wall
        mono_rtt = self.recv_mono - self.send_mono
        return abs(wall_rtt - mono_rtt) <= self.tolerance


def turns_from_env(raw: str | None) -> tuple[ScriptedTurn, ...]:
    """Parse SIM_SCRIPTED_TURNS: a JSON list of turns, each {"parts": [[text, pause_ms], ...]}."""
    if not raw:
        return ()
    data = json.loads(raw)
    return tuple(
        ScriptedTurn(parts=tuple((str(text), int(pause)) for text, pause in turn["parts"]))
        for turn in data
    )


async def run_scripted_turn(*, sender, clock, turn, synthesise, trail, sample_rate=16000):
    """Send one scripted turn (speech parts with pauses) through the paced sender.

    line_start/line_end are stamped around the whole turn on `clock`, so the span stays open
    through every scripted pause. They mark when the simulator began/ended handing frames to
    the sender and waiting for playout: the caller's local send/playout time, not the instant
    the remote worker heard the audio. Anything the network or the far-end jitter buffer adds
    after the last frame leaves the sender is not in this span.
    """
    # Synthesize every part first so the span excludes TTS time and each scripted pause is
    # exactly as long as specified (no synthesis gap counted as silence).
    synthesized = [(await synthesise(text), pause_ms) for text, pause_ms in turn.parts]
    start = clock()
    trail.append(("scripted_line_start", start))
    for frames, pause_ms in synthesized:
        trail.append(("scripted_part_start", clock()))
        for frame in frames:
            await sender.capture_frame(frame)
        trail.append(("scripted_part_end", clock()))
        for frame in silence_frames(pause_ms, sample_rate=sample_rate):
            await sender.capture_frame(frame)
        await sender.wait_for_playout()
    end = clock()
    trail.append(("scripted_line_end", end))
    return start, end


async def wait_until_listening(agent_state, disconnected, *, started=None, timeout=20.0):
    """Wait for the greeting to have begun and the agent to be listening before we speak.

    Speaking before the greeting finishes loses the caller's audio. If `started` is given (the
    Listener's first-agent-audio event), wait for the greeting to begin, then poll until the
    agent returns to "listening". Raises ConnectionError on disconnect or TimeoutError on timeout.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    if started is not None:
        await asyncio.wait_for(started.wait(), timeout)
    while True:
        if disconnected.is_set():
            raise ConnectionError("agent disconnected before it was listening")
        if agent_state() == "listening":
            return
        if loop.time() >= deadline:
            raise TimeoutError("agent did not reach listening")
        await asyncio.sleep(0.05)


def probe_bounds(probes, *, drift_ppm: float = 50.0, call_seconds: float = 0.0):
    """Offset bounds from round trips, widened by a clock-drift allowance over the call.

    Accepts Probe objects (wall-clock, with a discontinuity check) or plain
    (send_sim, worker_ts, recv_sim) tuples. Returns None when no consistent bound exists,
    including when a probe shows a wall-clock jump.
    """
    if probes and isinstance(probes[0], Probe):
        if any(not p.continuous for p in probes):
            return None
        trips = []
        for p in probes:
            trips.append((p.send_wall, p.worker_recv, p.recv_wall))
            trips.append((p.send_wall, p.worker_send, p.recv_wall))
        bounds = offset_bounds(trips)
    else:
        bounds = offset_bounds(probes)
    if bounds is None:
        return None
    drift = drift_ppm * 1e-6 * max(call_seconds, 0.0)
    return bounds[0] - drift, bounds[1] + drift


def probes_discontinuous(probes) -> bool:
    """True when a probe shows a wall-clock jump (only Probe objects carry that check)."""
    return any(isinstance(p, Probe) and not p.continuous for p in probes)


def timing_evidence(
    *,
    line_start: float,
    line_end: float,
    commit_ts: float | None,
    agent_audio_starts,
    probes,
    drift_ppm: float = 50.0,
    call_seconds: float = 0.0,
    max_uncertainty_ms: float = 100.0,
) -> dict:
    """Judge one line, mapping the worker-clock commit onto the simulator clock.

    The commit arrives on the worker clock, so it is mapped to a simulator-clock interval by the
    offset bound; agent audio starts are observed locally and already on the simulator clock. The
    inconclusive rules match judge_line_mapped: no bound, too much uncertainty, or an interval
    straddling a line boundary is inconclusive rather than guessed.
    """
    bounds = probe_bounds(probes, drift_ppm=drift_ppm, call_seconds=call_seconds)
    unavailable = {"premature_commit": None, "talk_over": None, "inconclusive": True}
    if bounds is None:
        reason = (
            "clock discontinuity" if probes_discontinuous(probes) else "offset bound unavailable"
        )
        return {**unavailable, "uncertainty_ms": None, "reason": reason}
    uncertainty_ms = (bounds[1] - bounds[0]) / 2 * 1000
    if uncertainty_ms > max_uncertainty_ms:
        return {
            **unavailable,
            "uncertainty_ms": uncertainty_ms,
            "reason": "mapping uncertainty too large",
        }
    result = {
        "premature_commit": False,
        "talk_over": False,
        "inconclusive": False,
        "uncertainty_ms": uncertainty_ms,
        "reason": "",
    }
    if commit_ts is not None:
        lo, hi = commit_ts - bounds[1], commit_ts - bounds[0]  # worker -> simulator interval
        if lo >= line_start and hi < line_end:
            result["premature_commit"] = True
        elif not (hi <= line_start or lo >= line_end):
            result["premature_commit"] = None
            result["inconclusive"] = True
            result["reason"] = "commit interval straddles a line boundary"
    result["talk_over"] = judge_line(
        line_start=line_start,
        line_end=line_end,
        commit_ts=None,
        agent_audio_starts=agent_audio_starts,
    )["talk_over"]
    return result


async def play_scripted_call(
    turns,
    *,
    transport,
    sender,
    clock,
    synthesise,
    trail,
    sample_rate: int = 16000,
    ready=None,
    on_ready=None,
    on_turn=None,
    drift_ppm: float = 50.0,
    max_uncertainty_ms: float = 100.0,
) -> dict:
    """Drive a scripted call: wait until the agent is ready, probe, send each turn, then judge.

    `ready()` is awaited before the first turn (e.g. wait for the greeting), then `on_ready()`
    (e.g. record the greeting as its own agent turn). `on_turn(turn, start, end)` is awaited after
    each turn so the caller can collect and record the agent's reply. transport.probe() returns
    timestamped round trips; transport.commits are the
    worker's caller_turn_committed times (worker clock) and transport.agent_audio_starts are
    the agent's audio starts the caller heard (simulator clock). Each commit is paired to the
    line whose span contains its mapped midpoint.
    """
    if ready is not None:
        await ready()
    if on_ready is not None:
        await on_ready()
    probes = list(await transport.probe())
    call_start = clock()
    spans = []
    for turn in turns:
        start, end = await run_scripted_turn(
            sender=sender,
            clock=clock,
            turn=turn,
            synthesise=synthesise,
            trail=trail,
            sample_rate=sample_rate,
        )
        spans.append((start, end))
        if on_turn is not None:
            await on_turn(turn, start, end)
    call_seconds = clock() - call_start
    probes += list(await transport.probe())
    bounds = probe_bounds(probes, call_seconds=call_seconds)
    midpoint = None if bounds is None else (bounds[0] + bounds[1]) / 2
    commits = list(transport.commits)
    audio = list(transport.agent_audio_starts)
    evidence = []
    for start, end in spans:
        commit = None
        if midpoint is not None:
            inside = [c for c in commits if start <= c - midpoint <= end]
            commit = inside[0] if inside else None
        verdict = timing_evidence(
            line_start=start,
            line_end=end,
            commit_ts=commit,
            agent_audio_starts=[a for a in audio if start <= a < end],
            probes=probes,
            drift_ppm=drift_ppm,
            call_seconds=call_seconds,
            max_uncertainty_ms=max_uncertainty_ms,
        )
        # Sender-side span: when the simulator handed the audio to the sender and waited for
        # playout. It cannot establish when the worker received the final audio frame.
        verdict["line_start"] = start
        verdict["line_end"] = end
        verdict["span_source"] = "caller_sender"
        evidence.append(verdict)
    return {"spans": spans, "probes": probes, "evidence": evidence}
