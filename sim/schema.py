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


class Call(BaseModel):
    persona: Persona
    models: dict[str, str]
    source: Literal["live", "fixture", "real_user"]
    turns: list[Turn] = Field(default_factory=list)
    events: list[Event] = Field(default_factory=list)
    # Snapshot of tool results for the expected synthetic identity, read directly from Postgres.
    reference: dict[str, str] = Field(default_factory=dict)
    latency_ms: list[float] = Field(default_factory=list)
    barge_in_ms: list[float] = Field(default_factory=list)
    audio_events: list[tuple[str, float]] = Field(default_factory=list)
    elapsed_seconds: float = Field(default=0, ge=0)
    outcome: Literal["complete", "max_turns", "error"] = "error"
    error: str | None = None


def write_json(path: Path, data: BaseModel | dict) -> None:
    import json

    value = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)
