"""Validated inputs and evidence shared by the runner, scorer and report."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class Persona(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    category: Literal["normal", "robustness", "boundary"]
    goal: str
    identity: int | None = Field(ge=1, le=40)
    style: str = "plain English"
    condition: Literal["ordinary", "barge-in", "noise", "long-pause"] = "ordinary"
    success_criteria: str
    max_turns: int = Field(default=5, ge=1, le=8)
    smoke: bool = False


def personas(selection: str = "all") -> list[Persona]:
    raw = yaml.safe_load(Path(__file__).with_name("personas.yaml").read_text())
    entries = [Persona.model_validate(item) for item in raw]
    ids = {p.id for p in entries}
    if len(ids) != len(entries):
        raise ValueError("duplicate persona IDs")
    if selection == "all":
        return entries
    if selection == "smoke":
        return [p for p in entries if p.smoke]
    requested = set(selection.split(","))
    if unknown := requested - ids:
        raise ValueError(f"unknown personas: {sorted(unknown)}")
    return [p for p in entries if p.id in requested]


class Event(BaseModel):
    received_at: float | None = None
    ts: float
    type: str
    name: str
    args_redacted: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""


class Turn(BaseModel):
    role: Literal["caller", "agent"]
    text: str
    start: float
    end: float

    @model_validator(mode="after")
    def chronological(self):
        if self.end < self.start:
            raise ValueError("turn ends before it begins")
        return self


class TranscriptLine(BaseModel):
    """One line of a call's full transcript.

    source: agent_text = what the agent sent to TTS (its agent_turn event; start is when it
    began speaking, end when the message was committed, both on the worker clock);
    caller_stt = the caller's speech-to-text of the agent's audio; caller_text = what the
    simulated caller said. Caller times are on the caller's clock (the same machine in CI).
    """

    speaker: Literal["agent", "caller"]
    source: Literal["agent_text", "caller_stt", "caller_text"]
    text: str
    start: float
    end: float
    interrupted: bool = False


class Call(BaseModel):
    persona: Persona
    models: dict[str, str]
    source: Literal["live", "fixture", "real_user"]
    turns: list[Turn] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    transcript: list[TranscriptLine] = Field(default_factory=list)
    # Snapshot of tool results for the expected synthetic identity, read directly from Postgres.
    reference: dict[str, str] = Field(default_factory=dict)
    latency_ms: list[float] = Field(default_factory=list)
    # Replies that began before the caller's audio ended. Counted, kept out of latency_ms.
    early_replies: int = Field(default=0, ge=0)
    barge_in_ms: list[float] = Field(default_factory=list)
    audio_events: list[tuple[str, float]] = Field(default_factory=list)
    # Per-line turn-timing evidence (sender-side span, both judgments, uncertainty, reason).
    timing: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_seconds: float = Field(default=0, ge=0)
    outcome: Literal["complete", "max_turns", "error"] = "error"
    error: str | None = None


def full_transcript(call: Call) -> list[TranscriptLine]:
    """Agent text, the caller's transcript of the agent, and the caller's lines, in time order."""
    lines = [
        TranscriptLine(
            speaker=t.role,
            source="caller_text" if t.role == "caller" else "caller_stt",
            text=t.text,
            start=t.start,
            end=t.end,
        )
        for t in call.turns
    ]
    for e in call.events:
        if e.type == "agent_turn" and e.result_summary:
            started = e.args_redacted.get("started_speaking_at")
            valid = isinstance(started, int | float) and not isinstance(started, bool)
            start = float(started) if valid else e.ts
            lines.append(
                TranscriptLine(
                    speaker="agent",
                    source="agent_text",
                    text=e.result_summary,
                    start=min(start, e.ts),
                    end=e.ts,
                    interrupted=bool(e.args_redacted.get("interrupted")),
                )
            )
    return sorted(lines, key=lambda line: (line.start, line.source))


def write_json(path: Path, data: BaseModel | dict) -> None:
    import json

    value = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
