"""Worker wiring that can be checked without LiveKit Cloud: settings, TTS choice, eval sinks."""

import asyncio
import json

import pytest
from livekit.agents import AgentSession, ConversationItemAddedEvent, inference, llm
from livekit.agents.language import LanguageCode
from livekit.agents.llm import ChatMessage
from livekit.plugins import groq

from agent import worker
from agent.session_state import (
    AGENT_TURN,
    CALLER_TURN_COMMITTED,
    EVAL_TOPIC,
    TOOL_CALL,
    EvalEvent,
    SessionState,
)

DB = {"AGENT_DATABASE_URL": "postgresql://agent_ro.ref:not-a-real-password@db.example:5432/x"}


def test_settings_defaults():
    s = worker.Settings.from_env(DB)
    assert (s.llm_model, s.llm_fallback_model, s.stt_model, s.stt_language) == (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "whisper-large-v3-turbo",
        "en",
    )
    assert (s.tts_provider, s.tts_model, s.tts_voice) == (
        "livekit",
        "inworld/inworld-tts-2-flash",
        "",
    )


def test_settings_overrides_and_groq_tts():
    env = DB | {
        "AGENT_TTS_PROVIDER": "Groq",
        "AGENT_LLM_MODEL": "qwen/qwen3.8-27b",
        "AGENT_LLM_FALLBACK_MODEL": "",  # empty disables the fallback
    }
    s = worker.Settings.from_env(env)
    assert (s.tts_provider, s.tts_model, s.tts_voice) == (
        "groq",
        "canopylabs/orpheus-v1-english",
        "autumn",
    )
    assert s.models() == {
        "llm": "groq/qwen/qwen3.8-27b",
        "stt": "groq/whisper-large-v3-turbo",
        "tts": "groq/canopylabs/orpheus-v1-english:autumn",
    }
    assert "password" not in json.dumps(s.models())  # model names only, never the DB URL


def test_build_llm_falls_back_to_a_second_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-real")
    adapter = worker.build_llm(worker.Settings.from_env(DB))
    assert isinstance(adapter, llm.FallbackAdapter)
    assert worker.Settings.from_env(DB).models()["llm_fallback"] == "groq/openai/gpt-oss-20b"
    single = worker.build_llm(worker.Settings.from_env(DB | {"AGENT_LLM_FALLBACK_MODEL": ""}))
    assert isinstance(single, groq.LLM)


def test_settings_reject_missing_db_url_and_unknown_tts():
    with pytest.raises(RuntimeError, match="AGENT_DATABASE_URL"):
        worker.Settings.from_env({})
    with pytest.raises(RuntimeError, match="AGENT_TTS_PROVIDER"):
        worker.Settings.from_env(DB | {"AGENT_TTS_PROVIDER": "acme"})


@pytest.fixture
def local_turn_detector(monkeypatch):
    """No dev-mode or LiveKit Cloud markers: inference.TurnDetector() is the local mini model."""
    for key in ("LIVEKIT_DEV_MODE", "LIVEKIT_REMOTE_EOT_URL"):
        monkeypatch.delenv(key, raising=False)


def built_session(settings: worker.Settings) -> tuple[AgentSession, float]:
    """An AgentSession with the worker's VAD and turn handling, built inside an event loop
    as entrypoint() builds it, plus the turn detector's English unlikely_threshold."""

    async def build() -> tuple[AgentSession, float]:
        session = AgentSession(
            vad=worker.build_vad(settings), turn_handling=worker.build_turn_handling(settings)
        )
        detector = session.turn_detection
        assert isinstance(detector, inference.TurnDetector)
        return session, await detector.unlikely_threshold(LanguageCode("en"))

    return asyncio.run(build())


def test_turn_taking_defaults_reach_the_session(local_turn_detector):
    session, threshold = built_session(worker.Settings.from_env(DB))
    assert session.options.endpointing["min_delay"] == 0.3
    assert session.options.endpointing["max_delay"] == 1.5  # LiveKit's own default is 2.5
    assert session.vad.min_silence_duration == 0.25
    assert session.options.interruption["enabled"] is True  # barge-in stays on
    assert session.options.preemptive_generation["enabled"] is False
    # no threshold override: the detector keeps its calibrated default
    default = asyncio.run(inference.TurnDetector().unlikely_threshold(LanguageCode("en")))
    assert threshold == default


def test_turn_taking_env_overrides_reach_the_session(local_turn_detector):
    env = DB | {
        "AGENT_MIN_ENDPOINTING_DELAY": "0.4",
        "AGENT_MAX_ENDPOINTING_DELAY": " 1.2 ",
        "AGENT_VAD_MIN_SILENCE": "0.3",
        "AGENT_EOT_UNLIKELY_THRESHOLD": "0.2",
    }
    session, threshold = built_session(worker.Settings.from_env(env))
    assert session.options.endpointing["min_delay"] == 0.4
    assert session.options.endpointing["max_delay"] == 1.2
    assert session.vad.min_silence_duration == 0.3
    assert threshold == 0.2
    assert session.options.interruption["enabled"] is True


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"AGENT_MAX_ENDPOINTING_DELAY": "fast"}, "must be a number"),
        ({"AGENT_MAX_ENDPOINTING_DELAY": "nan"}, "between"),
        ({"AGENT_MIN_ENDPOINTING_DELAY": "-0.1"}, "between"),
        ({"AGENT_VAD_MIN_SILENCE": "0"}, "between"),
        ({"AGENT_EOT_UNLIKELY_THRESHOLD": "1.5"}, "between"),
        ({"AGENT_MIN_ENDPOINTING_DELAY": "2", "AGENT_MAX_ENDPOINTING_DELAY": "1"}, "is below"),
    ],
)
def test_turn_taking_settings_reject_bad_values(overrides, message):
    with pytest.raises(RuntimeError, match=message):
        worker.Settings.from_env(DB | overrides)


def test_blank_turn_taking_values_use_defaults():
    blank = {
        "AGENT_MIN_ENDPOINTING_DELAY": "",
        "AGENT_MAX_ENDPOINTING_DELAY": " ",
        "AGENT_VAD_MIN_SILENCE": "",
        "AGENT_EOT_UNLIKELY_THRESHOLD": "",
    }
    s = worker.Settings.from_env(DB | blank)
    assert (s.min_endpointing_delay, s.max_endpointing_delay, s.vad_min_silence) == (0.3, 1.5, 0.25)
    assert s.eot_unlikely_threshold is None


def test_build_tts_picks_the_provider(monkeypatch):
    for key in ("GROQ_API_KEY", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(key, "test-not-real")
    assert isinstance(worker.build_tts(worker.Settings.from_env(DB)), inference.TTS)
    groq_settings = worker.Settings.from_env(DB | {"AGENT_TTS_PROVIDER": "groq"})
    assert isinstance(worker.build_tts(groq_settings), groq.TTS)


def test_agent_turns_become_eval_events():
    state = SessionState()
    on_item = worker.agent_turn_logger(state)
    on_item(ConversationItemAddedEvent(item=ChatMessage(role="user", content=["hello"])))
    on_item(
        ConversationItemAddedEvent(
            item=ChatMessage(role="assistant", content=["Your EMI is ₹2,833.33."], interrupted=True)
        )
    )
    on_item(
        ConversationItemAddedEvent(
            item=ChatMessage(
                role="assistant",
                content=["Due 5 January 2027. " + "x" * 2000],
                metrics={"started_speaking_at": 1700000000.5},
            )
        )
    )
    assert [(e.type, e.name, e.args_redacted, e.result_summary) for e in state.events] == [
        (AGENT_TURN, "assistant", {"interrupted": True}, "Your EMI is ₹2,833.33."),
        (
            AGENT_TURN,
            "assistant",
            {"interrupted": False, "started_speaking_at": 1700000000.5},
            "Due 5 January 2027. " + "x" * 2000,  # long replies are kept whole for grounding
        ),
    ]


def test_caller_turn_commit_is_emitted_as_a_timestamp_only_event():
    """The worker records when it ends the caller's turn, without the caller's text."""
    state = SessionState()
    on_item = worker.caller_turn_recorder(state)
    on_item(ConversationItemAddedEvent(item=ChatMessage(role="user", content=["4394, 20/12/1978"])))
    on_item(ConversationItemAddedEvent(item=ChatMessage(role="assistant", content=["Thanks."])))
    on_item(ConversationItemAddedEvent(item=ChatMessage(role="user", content=[""])))
    # Kept verbatim for verification, but the emitted event carries no caller text.
    assert state.caller_turns == ["4394, 20/12/1978"]
    assert [(e.type, e.name, e.args_redacted, e.result_summary) for e in state.events] == [
        (CALLER_TURN_COMMITTED, "caller", {}, ""),
    ]
    assert "4394" not in repr(state.events)  # never leaked into the event log


class _Participant:
    def __init__(self):
        self.sent = []

    async def publish_data(self, payload, *, reliable=True, topic=""):
        self.sent.append((payload, reliable, topic))


class _Room:
    def __init__(self, connected=True):
        self.local_participant = _Participant()
        self._connected = connected

    def isconnected(self):
        return self._connected


def test_data_channel_sink_publishes_each_event_on_eval_topic():
    async def scenario():
        room = _Room()
        sink = worker.DataChannelSink(room)
        state = SessionState(sinks=[sink])
        event = state.emit(TOOL_CALL, "get_next_emi", result_summary="ok")
        await sink.drain()
        return room, event

    room, event = asyncio.run(scenario())
    [(payload, reliable, topic)] = room.local_participant.sent
    assert topic == EVAL_TOPIC == "eval.events"
    assert reliable
    assert json.loads(payload) == json.loads(event.to_json())


def test_data_channel_sink_skips_when_room_not_connected():
    room = _Room(connected=False)
    SessionState(sinks=[worker.DataChannelSink(room)]).emit(TOOL_CALL, "x")
    assert room.local_participant.sent == []


def test_stdout_sink_prints_one_json_line(capsys):
    worker.stdout_sink(EvalEvent(1.5, TOOL_CALL, "get_outstanding", {}, "₹1,23,456.78"))
    line = capsys.readouterr().out.strip()
    topic, payload = line.split(" ", 1)
    assert topic == "eval.events"
    assert json.loads(payload)["result_summary"] == "₹1,23,456.78"


def test_identity_endpointing_raises_min_and_max_together():
    from agent.endpointing import identity_endpointing, restore_endpointing

    s = worker.Settings.from_env(DB | {"AGENT_IDENTITY_MIN_DELAY": "2.5"})
    up = identity_endpointing(s)
    assert up == {"min_delay": 2.5, "max_delay": 2.5}
    assert up["max_delay"] >= up["min_delay"]
    down = restore_endpointing(s)
    assert down == {"min_delay": s.min_endpointing_delay, "max_delay": s.max_endpointing_delay}


def test_identity_window_arms_then_restores_on_verified():
    from agent.endpointing import arm_identity_window

    class FakeSession:
        def __init__(self):
            self.calls = []

        def update_options(self, *, endpointing_opts):
            self.calls.append(endpointing_opts)

    s = worker.Settings.from_env(DB | {"AGENT_IDENTITY_MIN_DELAY": "2.5"})
    session, state = FakeSession(), SessionState()
    arm_identity_window(session, state, s)
    assert session.calls == [{"min_delay": 2.5, "max_delay": 2.5}]  # raised before identity
    state.mark_verified(7)
    assert state.verified is True
    assert session.calls[-1] == {
        "min_delay": s.min_endpointing_delay,
        "max_delay": s.max_endpointing_delay,
    }  # restored once identity passes
    assert len(session.calls) == 2


def test_identity_window_off_at_zero_leaves_endpointing_unchanged():
    from agent.endpointing import arm_identity_window

    class FakeSession:
        def __init__(self):
            self.calls = []

        def update_options(self, *, endpointing_opts):
            self.calls.append(endpointing_opts)

    s = worker.Settings.from_env(DB)  # AGENT_IDENTITY_MIN_DELAY unset -> 0 (window off)
    session, state = FakeSession(), SessionState()
    arm_identity_window(session, state, s)
    assert session.calls == []  # nothing raised; shipped defaults apply
    assert state.on_verified is None
