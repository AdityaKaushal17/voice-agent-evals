"""One command: the scripted turn-cut run, live, with the worker in `dev` mode.

The worker runs in `dev` mode, which resolves the hosted turn-detector-v1 (the detector the
deployed agent uses), not the v1-mini the local `start` mode picks. One scripted call is made
per case in scoring/turncut_cases.yaml; the per-line evidence is written to
docs/turncut-results.json and a table to docs/turncut-results.md.

    AGENT_IDENTITY_MIN_DELAY=2.5 uv run python -m sim.turncut --run-id turncut-20261227

Live calls: five, one per case (the last one is the reported 3.5 s limit). This command spends
live-call quota, so it is never run by CI.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scoring.turncut import cases, line_records, table, turns_for, verdict

PERSONA = "next-emi"
AGENT_NAME = "emi-local"  # the local worker; never the deployed emi-agent
DOCS_JSON = Path("docs/turncut-results.json")
DOCS_TABLE = Path("docs/turncut-results.md")


def start_worker(env: dict, log_path: Path) -> subprocess.Popen:
    """The worker in dev mode: hosted turn-detector-v1, the detector the deployed agent uses.

    Its log is saved alongside the call it serves, so a missing event or a detector fallback can
    be read back from the files later instead of from a terminal that is gone.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "agent.worker", "dev"], env=env, stdout=log, stderr=log
        )


def worker_log_path(run_id: str, runs: Path = Path("runs")) -> Path:
    """Where a case's worker log goes: beside the run directory, never inside it.

    sim.run creates runs/<run-id>/ with exist_ok=False, so anything that pre-creates that
    directory makes the call fail with FileExistsError.
    """
    return runs / f"{run_id}.worker.log"


def run_case(case: dict, run_id: str, env: dict) -> Path:
    """One scripted call for one case; returns the run directory it wrote."""
    call_env = {
        **env,
        "SIM_SCRIPTED_TURNS": json.dumps(turns_for(case)),
    }
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.run",
            "--personas",
            PERSONA,
            "--run-id",
            run_id,
            "--max-minutes",
            "5",
        ],
        env=call_env,
        check=True,
    )
    return Path("runs") / run_id


def read_call(run_dir: Path) -> dict:
    paths = [p for p in sorted(run_dir.glob("*.json")) if p.name != "manifest.json"]
    if len(paths) != 1:
        raise ValueError(f"{run_dir}: expected one call JSON, found {len(paths)}")
    return json.loads(paths[0].read_text())


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--identity-min-delay",
        default=os.environ.get("AGENT_IDENTITY_MIN_DELAY", "0"),
        help="AGENT_IDENTITY_MIN_DELAY for the worker (2.5 = identity window on)",
    )
    parser.add_argument(
        "--ab-current", nargs=5, metavar="RUN_DIR", help="five current-arm runs for the A/B verdict"
    )
    parser.add_argument(
        "--ab-fixed", nargs=5, metavar="RUN_DIR", help="five fixed-arm runs for the A/B verdict"
    )
    args = parser.parse_args()

    # Both the worker and the calls must register against the local agent name, even if .env
    # names the deployed agent: otherwise the scripted caller would talk to a stranger's worker.
    env = {
        **os.environ,
        "LIVEKIT_AGENT_NAME": AGENT_NAME,
        "AGENT_IDENTITY_MIN_DELAY": args.identity_min_delay,
        "AGENT_LLM_FALLBACK_MODEL": "",
    }
    plan = cases()
    records = []
    failed: list[str] = []
    for case in plan:
        run_id = f"{args.run_id}-{case['id']}"
        # The log must NOT live inside runs/<run-id>/: that is the directory sim.run creates with
        # exist_ok=False, so pre-creating it makes the call fail with FileExistsError.
        worker = start_worker(env, worker_log_path(run_id))
        try:
            time.sleep(8)  # let the worker join before the call
            run_dir = run_case(case, run_id, env)
            call = read_call(run_dir)
        except Exception as error:  # keep going: one bad call must not lose the rest
            failed.append(f"{case['id']}: call failed ({type(error).__name__})")
            continue
        finally:
            worker.terminate()
            worker.wait(timeout=30)
        for index, record in enumerate(line_records(call)):
            records.append({"case": case["id"], "line": index, **record})

    result = verdict(records, plan)
    if failed:
        result = {"verdict": "FAIL", "failures": [*failed, *result["failures"]]}
    DOCS_JSON.write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "identity_min_delay": float(args.identity_min_delay),
                "records": records,
                "verdict": result,
            },
            indent=2,
        )
        + "\n"
    )
    DOCS_TABLE.write_text(
        f"# Turn-cut results — {args.run_id}\n\n"
        f"`AGENT_IDENTITY_MIN_DELAY={args.identity_min_delay}`, worker in `dev` mode.\n\n"
        + table(records, plan)
        + f"\n\nVerdict: **{result['verdict']}**\n"
    )
    print(table(records, plan))
    print(result["verdict"])
    for failure in result["failures"]:
        print(" -", failure)

    if args.ab_current and args.ab_fixed:
        from scoring.timing import call_timing_flags, identity_window_verdict

        ab = identity_window_verdict(
            [call_timing_flags(read_call(Path(p))) for p in args.ab_current],
            [call_timing_flags(read_call(Path(p))) for p in args.ab_fixed],
        )
        print(json.dumps(ab, indent=2))


def load_env() -> None:
    from dotenv import load_dotenv

    load_dotenv()


if __name__ == "__main__":
    main()
