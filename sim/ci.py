"""Run the worker from the revision under test with a unique dispatch name."""

import argparse
import datetime as dt
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

from sim.preflight import configure_credentials

REQUIRED = (
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "AGENT_DATABASE_URL",
    "GROQ_API_KEY",
    "SIM_LLM_MODEL",
    "JUDGE_MODEL",
)


def main():
    load_dotenv()
    configure_credentials()
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("smoke", "all"))
    parser.add_argument("run_id")
    args = parser.parse_args()
    if (
        not os.getenv("AGENT_DATABASE_URL")
        and args.suite == "smoke"
        and os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("EVAL_DISPOSABLE_DB") == "true"
    ):
        from db.seed import apply, generate

        password = secrets.token_urlsafe(30)
        # This fixed loopback DSN exclusively targets the ephemeral Actions service.
        apply(
            "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
            generate(dt.date.today()),
            password,
        )
        os.environ["AGENT_DATABASE_URL"] = (
            f"postgresql://agent_ro:{password}@127.0.0.1:5432/postgres"
        )
        os.environ["EVAL_DATABASE_SOURCE"] = "disposable synthetic Postgres"
        print("Seeded 40 synthetic customers for this smoke run.", flush=True)
    missing = [key for key in REQUIRED if not os.getenv(key)]
    if missing:
        raise SystemExit("Missing configuration: " + ", ".join(missing))
    os.environ["LIVEKIT_AGENT_NAME"] = "emi-eval-" + args.run_id
    folder = Path("runs") / args.run_id
    with tempfile.TemporaryFile(mode="w+b") as log:
        worker = subprocess.Popen(
            [sys.executable, "-m", "agent.worker", "start"], stdout=log, stderr=log
        )
        try:
            ready = False
            for _ in range(90):
                if worker.poll() is not None:
                    break
                # pread leaves the worker's current output offset intact
                if b"registered worker" in os.pread(log.fileno(), 512_000, 0).lower():
                    ready = True
                    break
                time.sleep(1)
            if not ready:
                raise SystemExit(
                    "worker did not register; check LiveKit project and worker configuration"
                )
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sim.run",
                    "--personas",
                    args.suite,
                    "--run-id",
                    args.run_id,
                ],
                check=False,
            )
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    subprocess.run([sys.executable, "-m", "scoring.aggregate", str(folder)], check=True)
    score = str(folder / "scorecard.json")
    subprocess.run([sys.executable, "-m", "report.build", score], check=True)
    subprocess.run([sys.executable, "-m", "scoring.gate", score], check=True)
    raise SystemExit(run.returncode)


if __name__ == "__main__":
    main()
