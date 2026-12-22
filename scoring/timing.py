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


def call_timing_flags(call: dict) -> dict:
    """Per-call flags for the identity-window rule, read from a call JSON.

    Commit times use `received_at` (the simulator clock, the clock the sender-side `line_end`
    is on), falling back to the worker `ts` only when it is absent.
    """
    timing = (call.get("timing") or [{}])[0]
    line_end = timing.get("line_end")
    commits = [
        event.get("received_at") if event.get("received_at") is not None else event.get("ts")
        for event in call.get("events", [])
        if event.get("type") == "caller_turn_committed"
    ]
    commit_after_end = line_end is not None and any(
        ts is not None and ts >= line_end for ts in commits
    )
    return {
        "early": timing.get("premature_commit"),
        "talk_over": timing.get("talk_over"),
        "commit_after_end": bool(commit_after_end),
    }


def identity_window_verdict(current, fixed) -> dict:
    """Decide Option A from two arms of five calls (see docs/release-test-plan.md).

    Each arm is a list of call_timing_flags dicts. `early` is True/False/None (None = no verdict,
    e.g. no commit seen). PASS requires the fixed arm's commit seen after the line end in every
    call, so "not early because no commit was seen" cannot pass. The test is only valid when the
    current arm shows at least 4 of 5 early turn ends.
    """
    current_early = sum(1 for call in current if call["early"] is True)
    fixed_early = sum(1 for call in fixed if call["early"] is True)
    fixed_talk = sum(1 for call in fixed if call["talk_over"] is True)
    commit_after_end_all = bool(fixed) and all(call["commit_after_end"] for call in fixed)
    if current_early < 4:
        verdict, reason = "INVALID", "current arm showed fewer than 4 of 5 early turn ends"
    elif fixed_early <= 1 and fixed_talk == 0 and commit_after_end_all:
        verdict, reason = "PASS", "fixed arm within limits and every commit seen after the line"
    elif fixed_early >= 3:
        verdict, reason = "FAIL", "fixed arm ended early in 3 or more of 5 calls"
    else:
        verdict, reason = "INCONCLUSIVE", "not enough early turn ends to decide either way"
    return {
        "verdict": verdict,
        "reason": reason,
        "current_early": current_early,
        "fixed_early": fixed_early,
        "fixed_talk_overs": fixed_talk,
        "commit_after_end_all": commit_after_end_all,
    }
