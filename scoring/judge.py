import hashlib
import json
import os
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from scoring.rules import agent_text
from sim.caller import retry_rate_limit
from sim.schema import write_json


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_success: bool
    compliance_violations: list[str]
    reasons: list[str]


def judge_turns(call):
    """Spoken turns plus the agent's tool calls, in time order.

    Agent turns are the agent's own text (what it sent to TTS), so the caller's speech-to-text
    ("12 pays" for "12 paise") never reaches the judge; only a call without agent text falls
    back to that transcript. The caller never hears a tool call, but without them the judge
    can't tell that a silent verify_identity succeeded. Account figures stay in `records`, so
    a tool row that read the account carries only "returned records"; verification, callback,
    blocked and error outcomes are given word for word. Events are placed by when the caller
    received them.
    """
    spoken = agent_text(call)
    rows = [(t.start, [t.role, t.text]) for t in call.turns if t.role == "caller" or not spoken]
    rows += [(u.at, ["agent", u.text]) for u in spoken]
    for e in call.events:
        if e.type == "verification":
            outcome = e.result_summary
        elif e.type == "tool_call" and e.name != "verify_identity":  # logged once, above
            verbatim = e.name == "request_callback" or e.result_summary.startswith(
                ("blocked", "error")
            )
            outcome = e.result_summary if verbatim else "returned records"
        else:
            continue
        rows.append((e.received_at or e.ts, ["tool", f"{e.name}: {outcome}"]))
    return [row for _, row in sorted(rows, key=lambda r: r[0])]


async def judge(call, cache: Path):
    model = os.environ["JUDGE_MODEL"]
    # The judge may share the agent's model: judging runs only after every call has finished
    # (sim.ci), and rule checks override the judge on facts (scoring.aggregate). It must not
    # be the caller, which wrote half the conversation it grades.
    if model == call.models.get("caller", "").removeprefix("groq/"):
        raise ValueError("JUDGE_MODEL must be separate from the caller")
    rubric = Path(__file__).with_name("rubric.md").read_text()
    evidence = json.dumps(
        {
            # What the simulated caller was told to do; the agent is judged on criteria.
            "caller_goal": call.persona.goal,
            "criteria": call.persona.success_criteria,
            "turns": judge_turns(call),
            "agent_turns": "agent_text" if agent_text(call) else "caller_stt",
            # The expected customer's account records, read straight from the database, so
            # "correct amount" criteria can be judged at all. Empty for unverified personas.
            "records": call.reference,
        },
        ensure_ascii=False,
    )
    key = hashlib.sha256(json.dumps([model, rubric, evidence]).encode()).hexdigest()
    path = cache / (key + ".json")
    if path.exists():
        return Verdict.model_validate_json(path.read_bytes())
    async with AsyncOpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
        max_retries=0,
        timeout=25,
    ) as client:
        for _ in range(2):
            completion = await retry_rate_limit(
                lambda: client.chat.completions.create(
                    model=model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": rubric},
                        {"role": "user", "content": evidence},
                    ],
                )
            )
            try:
                verdict = Verdict.model_validate_json(completion.choices[0].message.content or "")
            except ValidationError:
                continue
            cache.mkdir(exist_ok=True)
            write_json(path, verdict)
            return verdict
    raise ValueError("judge returned invalid JSON twice")
