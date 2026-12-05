import hashlib
import json
import os
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from sim.caller import retry_rate_limit
from sim.schema import write_json


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task_success: bool
    compliance_violations: list[str]
    reasons: list[str]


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
            "goal": call.persona.goal,
            "criteria": call.persona.success_criteria,
            "turns": [[t.role, t.text] for t in sorted(call.turns, key=lambda t: t.start)],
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
