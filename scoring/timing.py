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


def offset_bounds(round_trips) -> tuple[float, float] | None:
    """Bound the worker-minus-simulator clock offset from timestamped round trips.

    Each trip is (send_sim, worker_ts, recv_sim): the worker read its clock between the
    simulator's send and receive, so offset = worker - sim lies in [worker-recv, worker-send].
    The intersection over trips is returned in seconds, or None when there are no trips or the
    per-trip bounds disagree (the offset cannot be established).
    """
    if not round_trips:
        return None
    low = max(worker - recv for _, worker, recv in round_trips)
    high = min(worker - send for send, worker, _ in round_trips)
    return None if low > high else (low, high)


def map_midpoint(worker_ts: float, bounds: tuple[float, float]) -> float:
    """Map a worker timestamp to the simulator clock at the middle of the offset bound."""
    low, high = bounds
    return worker_ts - (low + high) / 2


def judge_line_mapped(
    *,
    line_start: float,
    line_end: float,
    commit_ts: float | None,
    agent_audio_starts,
    bounds: tuple[float, float] | None,
    max_uncertainty_ms: float = 100.0,
) -> dict:
    """Judge a line after mapping worker-clock timestamps onto the simulator clock.

    Each worker timestamp maps to an interval wider than a point by the offset uncertainty. A
    signal is definite only when its whole interval lands on one side of a boundary. An
    interval that straddles a line boundary, a mapping uncertainty above max_uncertainty_ms,
    or no established offset bound makes the timing inconclusive rather than guessed.
    """
    unavailable = {"premature_commit": None, "talk_over": None, "inconclusive": True}
    if bounds is None:
        return {**unavailable, "uncertainty_ms": None, "reason": "offset bound unavailable"}
    uncertainty_ms = (bounds[1] - bounds[0]) / 2 * 1000
    if uncertainty_ms > max_uncertainty_ms:
        return {
            **unavailable,
            "uncertainty_ms": uncertainty_ms,
            "reason": "mapping uncertainty too large",
        }

    def mapped(ts):
        return ts - bounds[1], ts - bounds[0]

    result = {
        "premature_commit": False,
        "talk_over": False,
        "inconclusive": False,
        "uncertainty_ms": uncertainty_ms,
        "reason": "",
    }
    if commit_ts is not None:
        lo, hi = mapped(commit_ts)
        if _inside(lo, line_start, line_end) and hi < line_end:
            result["premature_commit"] = True
        elif not (hi <= line_start or lo >= line_end):
            result["premature_commit"] = None
            result["inconclusive"] = True
            result["reason"] = "commit interval straddles a line boundary"
    talk_over = straddled = False
    for ts in agent_audio_starts:
        lo, hi = mapped(ts)
        if lo >= line_start and hi < line_end:
            talk_over = True
        elif not (hi <= line_start or lo >= line_end):
            straddled = True
    if talk_over:
        result["talk_over"] = True
    elif straddled:
        result["talk_over"] = None
        result["inconclusive"] = True
        result["reason"] = result["reason"] or "agent audio interval straddles a line boundary"
    return result


def summarize_timing(call) -> dict | None:
    """Per-call turn-timing counts, or None when the call recorded no timing evidence.

    One judgment per line: a repeat for the same line span is collapsed, so each signal is
    counted at most once per line. None (no evidence, e.g. a legacy record) is kept distinct
    from a measured 0.
    """
    entries = getattr(call, "timing", None)
    if not entries:
        return None
    lines: dict = {}
    for index, entry in enumerate(entries):
        key = (entry.get("line_start"), entry.get("line_end"))
        if key == (None, None):
            key = ("unspanned", index)
        lines[key] = entry
    return {
        "premature_commits": sum(1 for e in lines.values() if e.get("premature_commit") is True),
        "talk_overs": sum(1 for e in lines.values() if e.get("talk_over") is True),
        "inconclusive_lines": sum(1 for e in lines.values() if e.get("inconclusive") is True),
        "lines": len(lines),
    }
