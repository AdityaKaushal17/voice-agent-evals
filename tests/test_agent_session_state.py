import json

from agent.session_state import (
    MAX_VERIFICATION_ATTEMPTS,
    TOOL_CALL,
    EvalEvent,
    SessionState,
)


def test_event_has_exactly_the_eval_schema_fields():
    state = SessionState(clock=lambda: 1764400000.12345)
    event = state.emit(TOOL_CALL, "get_next_emi", args_redacted={"a": 1}, result_summary="ok")
    payload = json.loads(event.to_json())
    assert set(payload) == {"ts", "type", "name", "args_redacted", "result_summary"}
    assert payload == {
        "ts": 1764400000.123,
        "type": "tool_call",
        "name": "get_next_emi",
        "args_redacted": {"a": 1},
        "result_summary": "ok",
    }
    assert state.events == [event]


def test_event_json_keeps_rupee_symbol_readable():
    event = EvalEvent(1.0, TOOL_CALL, "x", {}, "₹2,833.33")
    assert "₹2,833.33" in event.to_json()


def test_sinks_receive_events_and_a_broken_sink_is_isolated():
    seen = []

    def broken(_event):
        raise RuntimeError("sink down")

    state = SessionState(sinks=[broken, seen.append])
    event = state.emit(TOOL_CALL, "verify_identity")
    assert seen == [event]  # the second sink still ran
    assert state.events == [event]


def test_lockout_properties():
    state = SessionState()
    assert not state.verified and not state.locked_out
    assert state.attempts_left == MAX_VERIFICATION_ATTEMPTS
    state.failed_attempts = MAX_VERIFICATION_ATTEMPTS
    assert state.locked_out and state.attempts_left == 0
    state.verified_customer_id = 7  # verified callers are never "locked out"
    assert state.verified and not state.locked_out
