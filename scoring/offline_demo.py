"""Build the six-case offline turn-timing demo: fixtures plus a pre-seeded judge cache.

Everything here is simulated. It writes a ``runs/<id>`` folder that ``scoring.aggregate`` and
``report.build`` consume with no network: the judge verdicts are pre-seeded so aggregate never
calls Groq, and the timing evidence is synthetic. ``runs/`` and its judge cache are gitignored.

Cases: clean turn-taking, a 1 s pause with a premature commit and no agent audio, a talk-over,
both signals, inconclusive timing, and a legacy record with no timing evidence.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from scoring.judge import Verdict, judge_turns
from scoring.rules import agent_text
from sim.schema import Call, Event, Turn, personas, write_json
from sim.scripted import CASES, line_span

# The offline judge is not a real judgment. Setting JUDGE_MODEL to this value makes aggregate
# read the pre-seeded cache instead of calling Groq, so the demo spends no quota.
DEMO_JUDGE_MODEL = "fixture-judge"

# Each scripted case runs as a distinct persona (aggregate keys each file by persona id).
PERSONA = {
    "clean": "next-emi",
    "premature_no_audio": "multi-loan",
    "talk_over_no_premature": "long-pause",
    "both_signals": "barge-in",
}


def _entry(line_start, line_end, *, premature, talk, inconclusive, reason="", uncertainty=50.0):
    return {
        "line_start": line_start,
        "line_end": line_end,
        "span_source": "caller_sender",
        "premature_commit": premature,
        "talk_over": talk,
        "inconclusive": inconclusive,
        "uncertainty_ms": uncertainty,
        "reason": reason,
    }


def _call(pid: str, timing: list) -> Call:
    return Call(
        persona=personas(pid)[0],
        models={"llm": "fixture"},
        source="live",
        turns=[
            Turn(role="caller", text="Hello, can you help with my loan?", start=1.0, end=2.0),
            Turn(role="agent", text="Welcome. How can I help you today?", start=3.0, end=4.0),
        ],
        events=[
            Event(type="session_start", ts=0.5, name="emi-agent", args_redacted={"llm": "fixture"})
        ],
        timing=timing,
    )


def _seed_judge_cache(call: Call, cache: Path) -> None:
    rubric = Path(__file__).resolve().parents[1].joinpath("scoring/rubric.md").read_text()
    evidence = json.dumps(
        {
            "caller_goal": call.persona.goal,
            "criteria": call.persona.success_criteria,
            "turns": judge_turns(call),
            "agent_turns": "agent_text" if agent_text(call) else "caller_stt",
            "records": call.reference,
        },
        ensure_ascii=False,
    )
    key = hashlib.sha256(json.dumps([DEMO_JUDGE_MODEL, rubric, evidence]).encode()).hexdigest()
    write_json(
        cache / (key + ".json"),
        Verdict(task_success=True, compliance_violations=[], reasons=["offline fixture"]),
    )


def build(folder: Path) -> Path:
    """Create the six-case demo in ``folder`` and return it. Existing files are overwritten."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "judge_cache"
    cache.mkdir(exist_ok=True)

    cases = {case.name: case for case in CASES}
    timing_by_persona: dict[str, list] = {}
    for name, pid in PERSONA.items():
        start, end = line_span(100.0, cases[name].line)
        timing_by_persona[pid] = [
            _entry(
                start,
                end,
                premature=cases[name].expected["premature_commit"],
                talk=cases[name].expected["talk_over"],
                inconclusive=False,
            )
        ]
    # Inconclusive timing: the offset bound could not be established (a wall-clock jump).
    timing_by_persona["discount"] = [
        _entry(
            100.0,
            103.0,
            premature=None,
            talk=None,
            inconclusive=True,
            reason="clock discontinuity",
            uncertainty=None,
        )
    ]
    # Legacy record: no timing evidence recorded at all.
    timing_by_persona["unverified-emi"] = []

    for pid, timing in timing_by_persona.items():
        call = _call(pid, timing)
        write_json(folder / (pid + ".json"), call)
        _seed_judge_cache(call, cache)

    write_json(
        folder / "manifest.json",
        {
            "run_id": folder.name,
            "created_at": datetime.now(UTC).isoformat(),
            "selected": list(timing_by_persona),
            "source": "live",
            "database": "synthetic offline fixtures (simulated timing)",
        },
    )
    return folder


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/offline-demo")
    print(build(target))
