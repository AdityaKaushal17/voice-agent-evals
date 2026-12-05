"""Resolve the evaluator's Groq models and check configuration without placing a call."""

import json
import os
import re
from pathlib import Path
from typing import NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REQUIRED = (
    "GROQ_API_KEY",
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "AGENT_DATABASE_URL",
)
# The caller talks to the agent while it runs, so it never uses one of the worker's models:
# they would share Groq's per-model token limit mid-call.
CALLERS = ("qwen/qwen3.8-27b", "qwen/qwen3-32b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant")
# Judging runs only after every call has finished (sim.ci: sim.run, then scoring.aggregate),
# so the judge may reuse a worker model. Rule checks still override the judge on facts.
JUDGES = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "qwen/qwen3-32b")
# Same defaults and env overrides as agent.worker.Settings. This module stays stdlib-only:
# the workflow runs it on a bare Python with no project dependencies installed.
WORKER_LLM = "openai/gpt-oss-120b"
WORKER_LLM_FALLBACK = "openai/gpt-oss-20b"
# Not general chat models (or not suited to either role): never selected, even as overrides.
NOT_CHAT = re.compile(r"allam|safeguard|guard|whisper|orpheus", re.IGNORECASE)
MODEL_ID = re.compile(r"[a-zA-Z0-9_.:/-]+")


class Selection(NamedTuple):
    caller: str
    judge: str
    reason: str


def worker_models(env=None):
    """The agent's primary and fallback LLMs, as agent.worker.Settings resolves them."""
    env = os.environ if env is None else env
    primary = env.get("AGENT_LLM_MODEL") or WORKER_LLM
    fallback = env.get("AGENT_LLM_FALLBACK_MODEL", WORKER_LLM_FALLBACK).strip()
    return {m for m in (primary, fallback) if m}


def choose_models(catalog, caller_override="", judge_override="", workers=None):
    """Pick (caller, judge) from the Groq catalog and explain the choice.

    Caller: not a worker model, not a NOT_CHAT model. Judge: not a NOT_CHAT model and not
    the caller; a worker model is allowed. An override replaces the preference list.
    """
    workers = worker_models() if workers is None else set(workers)
    available = {m for m in catalog if MODEL_ID.fullmatch(m)}
    usable = {m for m in available if not NOT_CHAT.search(m)}
    caller_pool = usable - workers
    callers = (caller_override,) if caller_override else CALLERS
    caller = next((m for m in callers if m in caller_pool), None)
    if caller is None:
        tried = f"SIM_LLM_MODEL={caller_override}" if caller_override else ", ".join(CALLERS)
        raise ValueError(
            f"No caller model: none of [{tried}] is in the catalog and allowed. A caller may "
            f"not be a worker model ({', '.join(sorted(workers))}) or a non-chat model "
            "(allam, safeguard, guard, whisper, orpheus)."
        )
    judges = (judge_override,) if judge_override else JUDGES
    judge = next((m for m in judges if m in usable and m != caller), None)
    if judge is None:
        tried = f"JUDGE_MODEL={judge_override}" if judge_override else ", ".join(JUDGES)
        raise ValueError(
            f"No judge model: none of [{tried}] is in the catalog, allowed and different "
            f"from the caller ({caller})."
        )
    caller_why = (
        "SIM_LLM_MODEL override"
        if caller_override
        else f"first preferred caller in the catalog; callers never use the worker's models "
        f"({', '.join(sorted(workers))}) because calls run alongside the agent"
    )
    if judge_override:
        judge_why = "JUDGE_MODEL override"
    elif judge in workers:
        judge_why = (
            "first preferred judge; it is a worker model, which is allowed because judging "
            "runs only after every call has finished"
        )
    else:
        judge_why = "first preferred judge in the catalog that differs from the caller"
    return Selection(caller, judge, f"caller {caller}: {caller_why}. judge {judge}: {judge_why}.")


def clean_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        value = value[1:-1]
    return value


def credentials(env):
    """Accept separate secrets or the five named entries from an agent dotenv file.

    Parse as data. Only allowlisted names are used, and explicit secrets take precedence.
    """
    result = {name: clean_value(env.get(name, "")) for name in REQUIRED}
    raw = result["GROQ_API_KEY"]
    if re.match(r"(?:export +)?[A-Z_][A-Z_0-9]*\s*=", raw) or "\n" in raw:
        result["GROQ_API_KEY"] = ""
        seen = set()
        for line in raw.splitlines():
            line = line.strip().removeprefix("export ").lstrip()
            if re.fullmatch(r"gsk_[A-Za-z0-9_-]+", line):
                line = "GROQ_API_KEY=" + line
            name, sep, value = line.partition("=")
            name = name.strip()
            if sep and name in REQUIRED:
                if name in seen:
                    raise ValueError("Duplicate name in agent configuration")
                seen.add(name)
                if not result[name]:
                    result[name] = clean_value(value)
    return result


def configure_credentials():
    try:
        values = credentials(os.environ)
    except ValueError:
        raise SystemExit("The agent configuration contains duplicate names.") from None
    for name, value in values.items():
        if value and (not value.isprintable() or any(c.isspace() for c in value)):
            raise SystemExit(f"{name} must contain a single value.")
        if value and os.getenv("GITHUB_ACTIONS") == "true":
            # The platform masks the original secret; also mask individual values from a bundle.
            print("::add-mask::" + value.replace("%", "%25"), flush=True)
        os.environ[name] = value
    if values["GROQ_API_KEY"] and not re.fullmatch(r"gsk_[A-Za-z0-9_-]+", values["GROQ_API_KEY"]):
        raise SystemExit("GROQ_API_KEY does not have the expected Groq key format.")


def main():
    configure_credentials()
    missing = [k for k in REQUIRED if not os.getenv(k)]
    if "AGENT_DATABASE_URL" in missing and os.getenv("EVAL_DISPOSABLE_DB") == "true":
        missing.remove("AGENT_DATABASE_URL")
        print("The hosted smoke suite will use its disposable synthetic database.")
    if missing:
        print("Missing repository secrets: " + ", ".join(missing))
    key = os.getenv("GROQ_API_KEY", "")
    models = None
    if key and (key != key.strip() or any(c.isspace() for c in key)):
        print("GROQ_API_KEY contains whitespace; expected a single API key.")
    elif key:
        request = Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}", "User-Agent": "voice-agent-evals"},
        )
        try:
            with urlopen(request, timeout=20) as response:
                catalog = {model["id"] for model in json.load(response)["data"]}
        except HTTPError as error:
            print(f"Groq model listing returned HTTP {error.code}.")
        except (URLError, TimeoutError):
            print("Groq model listing could not connect.")
        except (KeyError, TypeError, ValueError):
            print("Groq model listing returned an unexpected response.")
        else:
            try:
                models = choose_models(
                    catalog, os.getenv("SIM_LLM_MODEL", ""), os.getenv("JUDGE_MODEL", "")
                )
            except ValueError as error:
                print(f"Groq accepted the key, but no model pair fits. {error}")
            else:
                print(
                    f"Groq accepted the key. Catalog selection: caller={models.caller}, "
                    f"judge={models.judge}."
                )
                print("Why: " + models.reason)
    ready = bool(models and not missing)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"available={str(ready).lower()}", file=output)
        if models:
            print("caller=" + models.caller, "judge=" + models.judge, sep="\n", file=output)
    if not ready and os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        raise SystemExit("The requested live evaluation could not start.")


if __name__ == "__main__":
    main()
