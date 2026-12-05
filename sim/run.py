import argparse
import asyncio
import math
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from sim.caller import play_call
from sim.schema import Call, full_transcript, personas, write_json


async def run(args):
    selected = personas(args.personas)
    if not (
        1 <= args.concurrency <= 2
        and math.isfinite(args.max_minutes)
        and args.max_minutes >= 2 * len(selected)
    ):
        raise ValueError("allow two minutes per call and use concurrency 1 or 2")
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("invalid run ID")
    dest = Path("runs") / run_id
    dest.mkdir(parents=True, exist_ok=False)
    write_json(
        dest / "manifest.json",
        {
            "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "selected": [p.id for p in selected],
            "source": "live",
            "database": os.getenv("EVAL_DATABASE_SOURCE", "configured synthetic database"),
        },
    )
    semaphore = asyncio.Semaphore(args.concurrency)

    async def one(persona):
        async with semaphore:
            call = Call(persona=persona, models={}, source="live")
            start = time.monotonic()
            try:
                async with asyncio.timeout(120):
                    await play_call(call)
            except Exception as error:
                # Provider exceptions may contain response data. Keep output private and bounded.
                call.error = type(error).__name__
            call.elapsed_seconds = time.monotonic() - start
            call.transcript = full_transcript(call)
            write_json(dest / (persona.id + ".json"), call)
            print(persona.id, call.outcome, call.error or "", flush=True)
            return call

    calls = await asyncio.gather(*(one(persona) for persona in selected))
    print(
        f"Elapsed call attempts: {sum(c.elapsed_seconds for c in calls) / 60:.2f} minutes."
        " Provider billing is reported separately by LiveKit."
    )
    return int(any(c.error for c in calls))


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--personas", default="smoke")
    parser.add_argument("--run-id")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-minutes", type=float, default=60)
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
