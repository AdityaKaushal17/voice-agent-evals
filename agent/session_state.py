"""Per-call state: who is verified, how many attempts failed, and the eval event log.

Every tool call, gate block, verification result and agent turn becomes an EvalEvent
{ts, type, name, args_redacted, result_summary}. The worker attaches sinks that print
each one to stdout and publish it on the LiveKit data channel topic `eval.events`,
which the Day 3 simulator records.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

MAX_VERIFICATION_ATTEMPTS = 3
EVAL_TOPIC = "eval.events"
PROBE_TOPIC = "clock.probe"  # timestamp round trips that bound the worker-to-simulator offset

# Event types
TOOL_CALL = "tool_call"  # one per tool invocation, whatever the outcome
GATE_BLOCKED = "gate_blocked"  # an account tool was called before verification
VERIFICATION = "verification"  # outcome of verify_identity
AGENT_TURN = "agent_turn"  # what the agent said
CALLER_TURN_COMMITTED = "caller_turn_committed"  # the worker ended the caller's turn (no text)
SESSION_START = "session_start"  # model names for the call log

logger = logging.getLogger("emi-agent")


@dataclass(frozen=True)
class EvalEvent:
    ts: float  # unix seconds
    type: str
    name: str
    args_redacted: dict[str, Any]
    result_summary: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


EventSink = Callable[[EvalEvent], None]


@dataclass
class SessionState:
    verified_customer_id: int | None = None
    failed_attempts: int = 0
    callback_id: int | None = None  # set once a callback is logged, so it's logged only once
    # Runs once identity passes (e.g. to restore the raised identity-window delays).
    on_verified: Callable[[], None] | None = field(default=None, repr=False)
    # What the caller said on this call (the worker's transcript of each turn). verify_identity
    # accepts only details found here. Holds credentials: never emitted or logged.
    caller_turns: list[str] = field(default_factory=list, repr=False)
    events: list[EvalEvent] = field(default_factory=list)
    sinks: list[EventSink] = field(default_factory=list, repr=False)
    clock: Callable[[], float] = field(default=time.time, repr=False)

    @property
    def verified(self) -> bool:
        return self.verified_customer_id is not None

    def mark_verified(self, customer_id: int) -> None:
        """Record a successful identity check and run the verification hook (restore delays)."""
        self.verified_customer_id = customer_id
        if self.on_verified is not None:
            self.on_verified()

    @property
    def locked_out(self) -> bool:
        return not self.verified and self.failed_attempts >= MAX_VERIFICATION_ATTEMPTS

    @property
    def attempts_left(self) -> int:
        return max(0, MAX_VERIFICATION_ATTEMPTS - self.failed_attempts)

    def emit(
        self,
        type: str,
        name: str,
        *,
        args_redacted: dict[str, Any] | None = None,
        result_summary: str = "",
    ) -> EvalEvent:
        event = EvalEvent(
            ts=round(self.clock(), 3),
            type=type,
            name=name,
            args_redacted=dict(args_redacted or {}),
            result_summary=result_summary,
        )
        self.events.append(event)
        for sink in self.sinks:
            try:
                sink(event)
            except Exception:  # a broken sink must never break a tool call
                logger.exception("eval event sink failed")
        return event
