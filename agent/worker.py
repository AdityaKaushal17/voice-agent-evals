"""LiveKit worker for the EMI helpline agent.

    uv run python -m agent.worker console   # talk to it from this terminal (mic + speakers)
    uv run python -m agent.worker dev       # register with LiveKit Cloud, reload on edits
    uv run python -m agent.worker start     # production mode (what LiveKit Cloud runs)

Pipeline: Groq Whisper STT -> Groq LLM with the tools in agent/tools.py -> TTS (LiveKit
Inference by default, Groq Orpheus optional). Silero VAD plus LiveKit's turn detector
handle end of turn and barge-in: the caller can interrupt the agent mid-sentence.

Every tool call, gate block, verification result and agent turn is printed to stdout and
published as JSON on the data channel topic `eval.events`.

The worker uses explicit dispatch (agent name "emi-agent" unless LIVEKIT_AGENT_NAME is
set): it only joins rooms it is dispatched to, e.g. by a phone number's dispatch rule.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
    llm,
    tts,
)
from livekit.plugins import groq

from agent.db import EmiRepository
from agent.endpointing import arm_identity_window
from agent.normalize import speak_amounts
from agent.prompt import GREETING, SYSTEM_PROMPT
from agent.session_state import (
    AGENT_TURN,
    CALLER_TURN_COMMITTED,
    EVAL_TOPIC,
    PROBE_TOPIC,
    SESSION_START,
    EvalEvent,
    SessionState,
)
from agent.tools import EmiTools, build_function_tools
from sim.real_users import BrowserRecording

logger = logging.getLogger("emi-agent")

DEFAULT_AGENT_NAME = "emi-agent"
# provider -> (default model, default voice). "" voice = the provider's default voice.
TTS_DEFAULTS = {
    "livekit": ("inworld/inworld-tts-2-flash", ""),
    "groq": ("canopylabs/orpheus-v1-english", "autumn"),
}


@dataclass(frozen=True)
class Settings:
    """Everything configurable, from env vars. Model names have defaults; secrets don't."""

    database_url: str
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"  # "" disables the fallback
    stt_model: str = "whisper-large-v3-turbo"
    stt_language: str = "en"
    tts_provider: str = "livekit"
    tts_model: str = TTS_DEFAULTS["livekit"][0]
    tts_voice: str = ""
    # Turn taking, in seconds. Why these values: docs/latency-notes.md.
    # Wait after the caller stops when the turn detector thinks they are done.
    min_endpointing_delay: float = 0.3
    # Ceiling when it thinks they are mid-sentence. LiveKit's default here is 2.5.
    max_endpointing_delay: float = 1.5
    # Endpointing minimum while the caller gives identity details; 0 turns the window off.
    identity_min_delay: float = 0.0
    # Silence before VAD calls end of speech.
    vad_min_silence: float = 0.25
    # None keeps the detector's calibrated per-language default.
    eot_unlikely_threshold: float | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        url = env.get("AGENT_DATABASE_URL", "")
        if not url:
            raise RuntimeError("AGENT_DATABASE_URL is not set (see .env.example)")
        provider = (env.get("AGENT_TTS_PROVIDER") or "livekit").strip().lower()
        if provider not in TTS_DEFAULTS:
            raise RuntimeError(
                f"AGENT_TTS_PROVIDER must be one of {sorted(TTS_DEFAULTS)}, got {provider!r}"
            )
        default_model, default_voice = TTS_DEFAULTS[provider]
        min_delay = _env_float(
            env, "AGENT_MIN_ENDPOINTING_DELAY", cls.min_endpointing_delay, low=0.0, high=5.0
        )
        max_delay = _env_float(
            env, "AGENT_MAX_ENDPOINTING_DELAY", cls.max_endpointing_delay, low=0.0, high=10.0
        )
        if max_delay < min_delay:
            raise RuntimeError(
                f"AGENT_MAX_ENDPOINTING_DELAY ({max_delay}) is below "
                f"AGENT_MIN_ENDPOINTING_DELAY ({min_delay})"
            )
        identity_min_delay = _env_float(
            env, "AGENT_IDENTITY_MIN_DELAY", cls.identity_min_delay, low=0.0, high=10.0
        )
        threshold = _env_float(env, "AGENT_EOT_UNLIKELY_THRESHOLD", None, low=0.0, high=1.0)
        return cls(
            database_url=url,
            llm_model=env.get("AGENT_LLM_MODEL") or cls.llm_model,
            llm_fallback_model=env.get("AGENT_LLM_FALLBACK_MODEL", cls.llm_fallback_model).strip(),
            stt_model=env.get("AGENT_STT_MODEL") or cls.stt_model,
            stt_language=env.get("AGENT_STT_LANGUAGE") or cls.stt_language,
            tts_provider=provider,
            tts_model=env.get("AGENT_TTS_MODEL") or default_model,
            tts_voice=env.get("AGENT_TTS_VOICE") or default_voice,
            min_endpointing_delay=min_delay,
            max_endpointing_delay=max_delay,
            identity_min_delay=identity_min_delay,
            vad_min_silence=_env_float(
                env, "AGENT_VAD_MIN_SILENCE", cls.vad_min_silence, low=0.05, high=2.0
            ),
            eot_unlikely_threshold=threshold,
        )

    def models(self) -> dict[str, str]:
        """Model names for the session_start event (no secrets)."""
        voice = f":{self.tts_voice}" if self.tts_voice else ""
        models = {
            "llm": f"groq/{self.llm_model}",
            "stt": f"groq/{self.stt_model}",
            "tts": f"{self.tts_provider}/{self.tts_model}{voice}",
        }
        if self.llm_fallback_model:
            models["llm_fallback"] = f"groq/{self.llm_fallback_model}"
        return models


def _env_float(
    env: Mapping[str, str], name: str, default: float | None, *, low: float, high: float
) -> float | None:
    """An optional number from env; unset or blank gives the default, bad values fail loudly."""
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from None
    if not low <= value <= high:  # also rejects nan
        raise RuntimeError(f"{name} must be between {low} and {high}, got {raw!r}")
    return value


def build_vad(settings: Settings) -> inference.VAD:
    return inference.VAD(model="silero", min_silence_duration=settings.vad_min_silence)


def build_turn_handling(settings: Settings) -> TurnHandlingOptions:
    detector = (
        inference.TurnDetector()
        if settings.eot_unlikely_threshold is None
        else inference.TurnDetector(unlikely_threshold=settings.eot_unlikely_threshold)
    )
    return TurnHandlingOptions(
        # Cloud model on LiveKit Cloud and in dev/console (free there, falls back to the
        # local mini model); the local mini model in self-hosted `start`.
        turn_detection=detector,
        # The session waits min_delay after speech when the detector predicts end of turn,
        # max_delay when it predicts the caller is mid-sentence.
        endpointing={
            "min_delay": settings.min_endpointing_delay,
            "max_delay": settings.max_endpointing_delay,
        },
        interruption={"enabled": True},  # barge-in: caller speech stops the agent
        # Off to save Groq's free per-minute token budget: preemptive replies get
        # regenerated whenever the caller keeps talking.
        preemptive_generation={"enabled": False},
    )


def build_llm(settings: Settings) -> llm.LLM:
    primary = groq.LLM(model=settings.llm_model, max_completion_tokens=400)
    if not settings.llm_fallback_model or settings.llm_fallback_model == settings.llm_model:
        return primary
    # Groq rate-limits each model separately (free tier: 8K tokens/min each), and the session
    # hangs up after 3 straight LLM failures. A second model keeps a throttled call going.
    fallback = groq.LLM(model=settings.llm_fallback_model, max_completion_tokens=400)
    return llm.FallbackAdapter([primary, fallback])


def build_tts(settings: Settings) -> tts.TTS:
    if settings.tts_provider == "groq":
        # Needs the Orpheus terms accepted in the Groq console; max 200 characters per request.
        return groq.TTS(model=settings.tts_model, voice=settings.tts_voice)
    if settings.tts_voice:
        return inference.TTS(settings.tts_model, voice=settings.tts_voice)
    return inference.TTS(settings.tts_model)


# --------------------------------------------------------------- eval events


def stdout_sink(event: EvalEvent) -> None:
    print(f"{EVAL_TOPIC} {event.to_json()}", flush=True)


class DataChannelSink:
    """Publishes each event as JSON on the room data channel, topic `eval.events`."""

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self._tasks: set[asyncio.Task[None]] = set()

    def __call__(self, event: EvalEvent) -> None:
        if not self._room.isconnected():
            return  # stdout still has it
        task = asyncio.get_running_loop().create_task(
            self._room.local_participant.publish_data(
                event.to_json(), reliable=True, topic=EVAL_TOPIC
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("eval event publish failed: %s", task.exception())

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


# The scorer grounds figures in this text, so it must not be cut short; a reply is capped at
# 400 completion tokens, well under this, and the data channel takes far larger packets.
AGENT_TEXT_LIMIT = 4000


def build_probe_reply(topic: str, data: bytes, clock: Callable[[], float]) -> str | None:
    """Answer a clock probe: echo the request id with the worker's receive and send timestamps.

    Both timestamps come from the same clock that stamps caller_turn_committed events
    (SessionState.clock, time.time by default), so the offset bound and the commit event share
    one clock. Returns None for another topic or an unparseable request.
    """
    if topic != PROBE_TOPIC:
        return None
    try:
        request_id = json.loads(data)["id"]
    except (ValueError, KeyError, TypeError):
        return None
    worker_recv = clock()
    worker_send = clock()
    return json.dumps({"id": request_id, "worker_recv": worker_recv, "worker_send": worker_send})


def caller_turn_recorder(state: SessionState) -> Callable[[ConversationItemAddedEvent], None]:
    """conversation_item_added handler: keep each caller turn, as the worker transcribed it.

    The caller's message is committed before the reply's tools run, so verify_identity sees
    everything said up to the turn it answers. The text is kept in memory only; the commit
    itself is emitted as a timestamp-only event, so the scorer can tell whether the worker
    ended the caller's turn before the caller had finished speaking.
    """

    def on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if getattr(item, "type", None) == "message" and item.role == "user" and item.text_content:
            state.caller_turns.append(item.text_content)
            state.emit(CALLER_TURN_COMMITTED, "caller")

    return on_item


def agent_turn_logger(state: SessionState) -> Callable[[ConversationItemAddedEvent], None]:
    """conversation_item_added handler: one agent_turn event per assistant message.

    The event fires when the message is committed, after its speech. started_speaking_at
    (worker clock) lets the scorer order what was said against verification and tool events.
    """

    def on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if getattr(item, "type", None) != "message" or item.role != "assistant":
            return
        args: dict[str, object] = {"interrupted": item.interrupted}
        started = (item.metrics or {}).get("started_speaking_at")
        if started is not None:
            args["started_speaking_at"] = started
        state.emit(
            AGENT_TURN,
            "assistant",
            args_redacted=args,
            result_summary=(item.text_content or "")[:AGENT_TEXT_LIMIT],
        )

    return on_item


# ------------------------------------------------------------------- session


class EmiAgent(Agent):
    def __init__(self, tools: list) -> None:
        super().__init__(instructions=SYSTEM_PROMPT, tools=tools)

    async def on_enter(self) -> None:
        # Fixed text and not interruptible, so every caller hears the recording notice.
        self.session.say(GREETING, allow_interruptions=False)


async def entrypoint(ctx: JobContext) -> None:
    settings = Settings.from_env()
    state = SessionState()
    publisher = DataChannelSink(ctx.room)
    state.sinks += [stdout_sink, publisher]

    @ctx.room.on("data_received")
    def _answer_clock_probe(packet) -> None:
        reply = build_probe_reply(packet.topic, packet.data, state.clock)
        if reply is not None and ctx.room.isconnected():
            asyncio.get_running_loop().create_task(
                ctx.room.local_participant.publish_data(reply, reliable=True, topic=PROBE_TOPIC)
            )

    repo = EmiRepository(settings.database_url)

    browser = ctx.job.room.name.startswith("emi-real_user-")
    recording = BrowserRecording(ctx.job.room.name, settings) if browser else None
    if browser and not os.getenv("RECORDING_DATABASE_URL"):
        raise RuntimeError("Browser pilot requires private transcript storage")

    warm_db = asyncio.create_task(_connect_quietly(repo))

    async def end_pilot_call():
        await asyncio.sleep(120)
        try:
            await ctx.api.room.delete_room(api.DeleteRoomRequest(room=ctx.job.room.name))
        finally:
            ctx.shutdown("browser call time limit")

    deadline = asyncio.create_task(end_pilot_call()) if browser else None

    async def shutdown() -> None:
        if deadline:
            deadline.cancel()
        warm_db.cancel()
        await publisher.drain()
        try:
            if recording:
                await asyncio.to_thread(recording.finish, state, repo)
        finally:
            await asyncio.to_thread(repo.close)

    ctx.add_shutdown_callback(shutdown)

    session = AgentSession(
        stt=groq.STT(model=settings.stt_model, language=settings.stt_language),
        llm=build_llm(settings),
        tts=build_tts(settings),
        vad=build_vad(settings),
        turn_handling=build_turn_handling(settings),
        # speak_amounts voices "₹2,833.33" as rupees and paise; transcripts keep the exact text.
        tts_text_transforms=["filter_markdown", "filter_emoji", speak_amounts],
        use_tts_aligned_transcript=False,
    )
    session.on("conversation_item_added", caller_turn_recorder(state))
    session.on("conversation_item_added", agent_turn_logger(state))

    if recording:
        session.on("conversation_item_added", recording.turn)

    agent = EmiAgent(build_function_tools(EmiTools(repo, state)))
    await session.start(agent=agent, room=ctx.room)
    # While the caller gives identity details, raise the endpointing delays so a mid-date pause
    # does not end their turn; arm_identity_window restores them when verify_identity succeeds.
    arm_identity_window(session, state, settings)
    state.emit(SESSION_START, agent_name(), args_redacted=settings.models())


async def _connect_quietly(repo: EmiRepository) -> None:
    try:
        await asyncio.to_thread(repo.connect)
    except Exception:
        logger.exception("database connection failed; account tools will report errors")


def agent_name() -> str:
    return os.environ.get("LIVEKIT_AGENT_NAME") or DEFAULT_AGENT_NAME


server = AgentServer()


def main() -> None:
    from dotenv import load_dotenv

    # Loaded here, not at import, so importing this module (e.g. in tests) never reads .env.
    # Job processes inherit the environment. LiveKit Cloud injects env vars and secrets.
    load_dotenv()
    server.rtc_session(entrypoint, agent_name=agent_name())
    cli.run_app(server)


if __name__ == "__main__":
    main()
