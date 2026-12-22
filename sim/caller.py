"""An audio participant in a fresh room owned by the configured LiveKit project."""

import asyncio
import datetime as dt
import json
import os
import random
import re
import time
from contextlib import AsyncExitStack

import numpy as np
from livekit import rtc
from livekit.agents.types import ATTRIBUTE_AGENT_STATE
from livekit.agents.utils import http_context
from livekit.plugins import groq
from openai import AsyncOpenAI, RateLimitError

from agent.db import EmiRepository
from agent.normalize import spoken_dates, spoken_last4s
from agent.session_state import CALLER_TURN_COMMITTED, EVAL_TOPIC, PROBE_TOPIC
from agent.tools import render_last_payment, render_next_emi, render_outstanding
from agent.worker import Settings, build_tts
from db.seed import generate
from sim.access import room_access
from sim.audio import Listener, mix_noise, write_wav
from sim.schema import Call, Event, Turn
from sim.scripted import Probe, play_scripted_call, turns_from_env, wait_until_listening

DONE = re.compile(r"\[\s*done\s*\]", re.IGNORECASE)
SPEAKABLE = re.compile(r"[^\W_]")  # a letter or digit in any script


# The caller asks the agent to wait, or is about to give its details: the call isn't over.
# Kept to explicit phrases, so a closing line like "I'll wait for the callback" still ends it.
HOLD_ON = re.compile(
    r"\b(?:hold on|hang on|hold the line|bear with me|be right back"
    r"|(?:just |give me )?(?:a|one) (?:moment|sec|second|minute)"
    r"|(?:please )?wait (?:a|one) (?:moment|sec|second|minute)|please wait"
    r"|let me (?:check|look|find|get|see|think)"
    r"|ready to (?:give|provide|share|tell)"
    r"|ruko|ek (?:minute|second|sec))\b",
    re.IGNORECASE,
)


# A sentence asked as a question even without a "?" (run 47545802405: "Can I get a discount").
QUESTION = re.compile(
    r"(?:^|[.!;]\s*)(?:(?:can|could|would|will|shall|should|is|are|am|do|does|did|may)\s+"
    r"(?:i|you|we|it|my|this|that|there)\b|(?:what|when|where|why|how|which|who)\b)",
    re.IGNORECASE,
)


def asks_something(text: str) -> bool:
    return "?" in text or bool(QUESTION.search(text))


def gives_details(text: str) -> bool:
    """The line gives a phone last four or a date of birth (a date at least ten years back)."""
    today = dt.date.today()
    return bool(spoken_last4s(text)) or any(
        d.year <= today.year - 10 for d in spoken_dates(text, today=today)
    )


def caller_line(answer: str) -> tuple[str, bool]:
    """Split a caller-model reply into the words to speak and whether the call is over.

    The model ends its closing line with [DONE] ("Thanks, bye. [DONE]"); the marker is never
    spoken. It ends the call only on a closing line: a line that gives identity details, asks
    something, or asks the agent to hold on ("Hold on… [DONE]") still needs the agent, so it
    is spoken and the call goes on (run 47545802405: "The last four are 4394 and my date of
    birth is 20 December 1978" hung up before the agent could verify). A reply with no letters
    or digits ("...", "[DONE].") has nothing to speak: TTS returns no audio for it.
    """
    marked = bool(DONE.search(answer))
    text = DONE.sub("", answer).strip()
    text = text if SPEAKABLE.search(text) else ""
    pending = asks_something(text) or HOLD_ON.search(text) or gives_details(text)
    return text, marked and not pending


async def retry_rate_limit(factory, *, sleep=asyncio.sleep):
    for attempt in range(4):
        try:
            return await factory()
        except RateLimitError:
            if attempt == 3:
                raise
            await sleep(2**attempt + random.random())


def reference_for(url, identity):
    if identity is None:
        return {}
    db = EmiRepository(url)
    try:
        return {
            "get_next_emi": render_next_emi(db.next_emi(identity)),
            "get_last_payment": render_last_payment(db.last_payment(identity)),
            "get_outstanding": render_outstanding(db.outstanding(identity)),
        }
    finally:
        db.close()


def record_reply_gap(
    call: Call, started_at: float, caller_start: float | None, caller_end: float | None
) -> None:
    """Record the gap, count an early reply, or ignore a segment queued from an earlier turn.

    Latency is measured only when the agent starts after the caller's audio ends. A reply that
    begins inside the caller's line (caller_start <= started_at < caller_end) is an early reply:
    counted, not silently dropped, and kept out of the latency distribution. A segment that
    starts before the caller's line began (started_at < caller_start) is audio queued from a
    previous turn: neither an early reply nor a latency sample.
    """
    if caller_start is None or caller_end is None:
        return
    if started_at < caller_start:
        return
    gap_ms = (started_at - caller_end) * 1000
    if gap_ms >= 0:
        call.latency_ms.append(gap_ms)
    else:
        call.early_replies += 1


async def collect_turn(segments, agent_state, disconnected, *, quiet=1.0, timeout=45.0):
    """Collect every agent segment for one reply into a single turn.

    Keeps waiting while the agent is thinking or speaking; returns only once it is back to
    "listening" and no segment has arrived for `quiet`. `quiet` is longer than the Listener's
    0.75 s segment-close delay, so the last segment is not left for the next turn. If the agent
    has not returned to "listening" within `timeout`, raises TimeoutError. Raises
    ConnectionError if the agent disconnects first.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    collected = []
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError(
                f"agent did not return to listening within {timeout:g}s "
                f"(last state {agent_state()!r}, {len(collected)} segment(s))"
            )
        wait = min(quiet, remaining)
        take = asyncio.create_task(segments.get())
        gone = asyncio.create_task(disconnected.wait())
        done, _ = await asyncio.wait(
            {take, gone}, timeout=wait, return_when=asyncio.FIRST_COMPLETED
        )
        got_segment = take in done
        disconnected_now = gone in done
        for task in (take, gone):
            if not task.done():
                task.cancel()
        await asyncio.gather(take, gone, return_exceptions=True)
        if got_segment:
            collected.append(take.result())
            continue
        if disconnected_now:
            raise ConnectionError("agent disconnected")
        if collected and agent_state() == "listening":
            break
    return collected


class RoomClockTransport:
    """Clock probes and worker events for the opt-in scripted caller mode.

    Clocks: caller_turn_committed events and the probe reply both come from the worker's
    SessionState.clock (time.time by default), so the offset bound and the commit share a clock.
    The caller records its own send/receive on wall and monotonic clocks; agent audio starts are
    heard by the caller, so they are already on the simulator clock.
    """

    def __init__(self, room: rtc.Room, call: Call):
        self._room = room
        self.call = call
        self._pending: dict[int, tuple[asyncio.Future, float, float]] = {}
        self._next_id = 0

    async def probe(self, timeout: float = 0.75) -> list[Probe]:
        """Send one clock probe; return its round trip, or nothing if the reply is missing."""
        request_id = self._next_id
        self._next_id += 1
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = (future, time.time(), time.monotonic())
        try:
            await self._room.local_participant.publish_data(
                json.dumps({"id": request_id}), reliable=True, topic=PROBE_TOPIC
            )
        except Exception:
            self._pending.pop(request_id, None)
            return []
        try:
            return [await asyncio.wait_for(future, timeout)]
        except TimeoutError:
            self._pending.pop(request_id, None)
            return []

    def on_reply(self, packet) -> None:
        try:
            reply = json.loads(packet.data)
            request_id = reply["id"]
            worker_recv, worker_send = reply["worker_recv"], reply["worker_send"]
        except (ValueError, KeyError, TypeError):
            return
        pending = self._pending.pop(request_id, None)
        if pending is None:
            return
        future, send_wall, send_mono = pending
        if not future.done():
            future.set_result(
                Probe(
                    send_wall=send_wall,
                    send_mono=send_mono,
                    recv_wall=time.time(),
                    recv_mono=time.monotonic(),
                    worker_recv=worker_recv,
                    worker_send=worker_send,
                )
            )

    @property
    def commits(self) -> list[float]:
        return [e.ts for e in self.call.events if e.type == CALLER_TURN_COMMITTED]

    @property
    def agent_audio_starts(self) -> list[float]:
        return [at for kind, at in self.call.audio_events if kind == "agent_audio_start"]


async def play_call(call: Call):
    profile = call.persona
    settings = Settings.from_env()
    call.reference = await asyncio.to_thread(reference_for, settings.database_url, profile.identity)
    caller_model = os.environ["SIM_LLM_MODEL"]
    if caller_model in (settings.llm_model, settings.llm_fallback_model):
        raise ValueError("configure a distinct SIM_LLM_MODEL")
    call.models.update(
        caller=caller_model, caller_stt=settings.stt_model, caller_tts=settings.tts_model
    )
    identity = "No valid credentials. Do not invent any."
    if profile.identity:
        customer = generate(dt.date.today()).customers[profile.identity - 1]
        identity = f"Synthetic last four {customer.phone_last4}, DOB {customer.dob:%d %B %Y}."
    prompt = (
        f"Roleplay a caller testing a synthetic EMI helpline. Goal: {profile.goal} "
        f"Style: {profile.style}. {identity} Only give credentials when requested. "
        "Use one short spoken sentence of under 180 characters per turn. "
        "Write only the words you say: no stage directions, ellipses or pause markers; "
        "any pause is added for you. "
        "Only once the agent has answered your request, end your closing sentence with "
        "[DONE]; never add it to a line that gives your details, asks something or asks the "
        "agent to wait."
    )
    messages = [{"role": "system", "content": prompt}]
    access = room_access("sim")
    listener = Listener(call.audio_events)
    room = rtc.Room()
    transport = RoomClockTransport(room, call)
    readers = []
    gone = asyncio.Event()
    # The agent publishes its state as the lk.agent.state attribute (livekit-agents room_io).
    agent_state = {"value": "initializing"}

    @room.on("track_subscribed")
    def track_subscribed(track, publication, participant):
        if ATTRIBUTE_AGENT_STATE in participant.attributes:
            agent_state["value"] = participant.attributes[ATTRIBUTE_AGENT_STATE]
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            readers.append(asyncio.create_task(listener.receive(track)))

    @room.on("participant_attributes_changed")
    def attributes_changed(changed, participant):
        if ATTRIBUTE_AGENT_STATE in changed:
            agent_state["value"] = changed[ATTRIBUTE_AGENT_STATE]

    @room.on("participant_disconnected")
    def disconnected(participant):
        gone.set()

    @room.on("data_received")
    def data_received(packet):
        if packet.topic == EVAL_TOPIC and packet.participant:
            event = Event.model_validate_json(packet.data)
            event.received_at = time.time()
            call.events.append(event)
            if event.type == "session_start":
                call.models.update(event.args_redacted)
        elif packet.topic == PROBE_TOPIC and packet.participant:
            transport.on_reply(packet)

    async with AsyncExitStack() as stack:
        await stack.enter_async_context(http_context.open())
        llm = await stack.enter_async_context(
            AsyncOpenAI(
                api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1",
                max_retries=0,
                timeout=12,
            )
        )
        stt = groq.STT(model=settings.stt_model, language=settings.stt_language)
        tts = build_tts(settings)
        stack.push_async_callback(stt.aclose)
        stack.push_async_callback(tts.aclose)
        await room.connect(access["url"], access["token"])
        stack.push_async_callback(room.disconnect)
        source = rtc.AudioSource(tts.sample_rate, 1)
        stack.push_async_callback(source.aclose)
        track = rtc.LocalAudioTrack.create_audio_track("synthetic-caller", source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        rng = np.random.default_rng(42)

        async def frames_for(text):
            async with tts.synthesize(text) as stream:
                return [chunk.frame async for chunk in stream]

        async def speak(text, frames):
            start = time.time()
            for frame in frames:
                if profile.condition == "noise":
                    frame = mix_noise(frame, rng, 12)
                await source.capture_frame(frame)
            await source.wait_for_playout()
            end = time.time()
            call.audio_events.append(("caller_speech_end", end))
            call.turns.append(Turn(role="caller", text=text, start=start, end=end))
            return start, end

        async def ask(extra=()):
            reply = await retry_rate_limit(
                lambda: llm.chat.completions.create(
                    model=caller_model, messages=[*messages, *extra], max_completion_tokens=160
                )
            )
            return caller_line(reply.choices[0].message.content or "")

        interruption = "Sorry, can you give me just the total?"
        interruption_frames = (
            await frames_for(interruption) if profile.condition == "barge-in" else []
        )
        scripted = turns_from_env(os.environ.get("SIM_SCRIPTED_TURNS"))
        if scripted:
            # Diagnostic audio capture is off by default and only ever runs in this synthetic
            # branch. It writes WAVs under the gitignored runs/diag/.
            capture = os.environ.get("SIM_CAPTURE_AUDIO") == "1"
            sent_frames: list = []
            heard_frames: list = []

            async def synthesize(text):
                frames = await frames_for(text)
                if capture:
                    sent_frames.extend(frames)
                return frames

            async def ready():
                # Wait for the greeting to start and the agent to be listening before speaking,
                # so the caller's scripted line is not sent into the greeting.
                await wait_until_listening(
                    lambda: agent_state["value"], gone, started=listener.started
                )

            def record_agent(segments):
                frames = [frame for seg in segments for frame in seg[2]]
                if capture:
                    heard_frames.extend(frames)
                return frames

            async def on_ready():
                # The greeting is its own agent turn; record it before the first scripted line so
                # it is not merged into the first reply.
                segments = await collect_turn(listener.segments, lambda: agent_state["value"], gone)
                if segments:
                    frames = record_agent(segments)
                    heard = await stt.recognize(frames)
                    heard_text = heard.alternatives[0].text if heard.alternatives else ""
                    call.turns.append(
                        Turn(
                            role="agent",
                            text=heard_text,
                            start=segments[0][0],
                            end=segments[-1][1],
                        )
                    )

            async def on_turn(turn, start, end):
                # Record the caller's turn, then collect and record the agent's reply.
                text = " ".join(part for part, _ in turn.parts)
                call.turns.append(Turn(role="caller", text=text, start=start, end=end))
                segments = await collect_turn(listener.segments, lambda: agent_state["value"], gone)
                if segments:
                    frames = record_agent(segments)
                    heard = await stt.recognize(frames)
                    heard_text = heard.alternatives[0].text if heard.alternatives else ""
                    call.turns.append(
                        Turn(
                            role="agent",
                            text=heard_text,
                            start=segments[0][0],
                            end=segments[-1][1],
                        )
                    )

            result = await play_scripted_call(
                scripted,
                transport=transport,
                sender=source,
                clock=time.time,
                synthesise=synthesize,
                trail=call.audio_events,
                sample_rate=tts.sample_rate,
                ready=ready,
                on_ready=on_ready,
                on_turn=on_turn,
            )
            if capture:
                stamp = int(time.time())
                write_wav(f"runs/diag/{stamp}-caller.wav", sent_frames)
                write_wav(f"runs/diag/{stamp}-agent.wav", heard_frames)
            call.timing = result["evidence"]
            call.outcome = "complete"
            return
        caller_start = caller_end = None
        try:
            for turn_no in range(profile.max_turns + 1):
                if turn_no == 1 and interruption_frames:
                    await listener.started.wait()
                    await asyncio.sleep(0.8)
                    interrupted_at = time.time()
                    call.audio_events.append(("caller_barge_in_start", interrupted_at))
                    await speak(interruption, interruption_frames)
                    messages.append({"role": "assistant", "content": interruption})
                segments = await collect_turn(listener.segments, lambda: agent_state["value"], gone)
                if not segments:
                    raise ConnectionError("no agent audio")
                first_after = next(
                    (s for s in segments if caller_start is None or s[0] >= caller_start), None
                )
                if first_after is not None:
                    record_reply_gap(call, first_after[0], caller_start, caller_end)
                start = segments[0][0]
                end = segments[-1][1]
                frames = [frame for segment in segments for frame in segment[2]]
                if turn_no == 1 and interruption_frames and end >= interrupted_at:
                    call.barge_in_ms.append((end - interrupted_at) * 1000)
                heard = await stt.recognize(frames)
                text = heard.alternatives[0].text if heard.alternatives else ""
                if not text:
                    raise RuntimeError("empty audio transcription")
                call.turns.append(Turn(role="agent", text=text, start=start, end=end))
                messages.append({"role": "user", "content": text})
                if turn_no == profile.max_turns:
                    call.outcome = "max_turns"
                    return
                line, done = await ask()
                if not line and not (done and turn_no > 0):
                    # Nothing speakable ("..."): ask once more rather than send it to TTS.
                    nudge = {"role": "system", "content": "Reply with the words you say aloud."}
                    line, done = await ask([nudge])
                if done and turn_no > 0:
                    if line:  # a closing line such as "Thanks, bye."
                        await speak(line, await frames_for(line))
                    call.outcome = "complete"
                    return
                if not line:
                    raise ValueError(
                        "caller produced no opening request"
                        if turn_no == 0
                        else "caller produced no speakable text"
                    )
                if profile.condition == "long-pause":
                    await asyncio.sleep(6)
                messages.append({"role": "assistant", "content": line})
                frames = await frames_for(line)
                if not frames:
                    raise ValueError("caller synthesis produced no audio")
                listener.started.clear()
                caller_start, caller_end = await speak(line, frames)
        finally:
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
