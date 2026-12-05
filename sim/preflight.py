"""Resolve the evaluator's Groq models and check configuration without placing a call."""

import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REQUIRED = (
    "GROQ_API_KEY",
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "AGENT_DATABASE_URL",
)
CALLERS = ("llama-3.1-8b-instant", "qwen/qwen3.8-27b", "qwen/qwen3-32b", "llama-3.3-70b-versatile")
JUDGES = ("llama-3.3-70b-versatile", "qwen/qwen3.8-27b", "qwen/qwen3-32b")
WORKER_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}


def choose_models(catalog, caller_override="", judge_override=""):
    callers = (caller_override,) if caller_override else CALLERS
    judges = (judge_override,) if judge_override else JUDGES
    usable = {m for m in catalog if re.fullmatch(r"[a-zA-Z0-9_.:/-]+", m)} - WORKER_MODELS
    for caller in callers:
        for judge in judges:
            if caller in usable and judge in usable and caller != judge:
                return caller, judge
    raise ValueError("No distinct caller and judge models matched the Groq catalog and overrides.")


def main():
    missing = [k for k in REQUIRED if not os.getenv(k)]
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
            models = choose_models(catalog, os.getenv("SIM_LLM_MODEL"), os.getenv("JUDGE_MODEL"))
            print(
                f"Groq accepted the key. Catalog selection: caller={models[0]}, judge={models[1]}."
            )
        except HTTPError as error:
            print(f"Groq model listing returned HTTP {error.code}.")
        except (URLError, TimeoutError):
            print("Groq model listing could not connect.")
        except (KeyError, ValueError):
            print("No compatible model pair found. Check SIM_LLM_MODEL and JUDGE_MODEL overrides.")
    ready = bool(models and not missing)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"available={str(ready).lower()}", file=output)
        if models:
            print("caller=" + models[0], "judge=" + models[1], sep="\n", file=output)
    if not ready and os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        raise SystemExit("The requested live evaluation could not start.")


if __name__ == "__main__":
    main()
