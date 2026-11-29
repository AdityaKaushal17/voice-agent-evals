"""Worker wiring that can be checked without LiveKit Cloud: settings, TTS choice, eval sinks."""

import asyncio
import json

import pytest
from livekit.agents import ConversationItemAddedEvent, inference, llm
from livekit.agents.llm import ChatMessage
from livekit.plugins import groq

from agent import worker
from agent.session_state import AGENT_TURN, EVAL_TOPIC, TOOL_CALL, EvalEvent, SessionState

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
    assert [(e.type, e.name, e.args_redacted, e.result_summary) for e in state.events] == [
        (AGENT_TURN, "assistant", {"interrupted": True}, "Your EMI is ₹2,833.33.")
    ]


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
