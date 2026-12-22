"""Read a worker's debug log for end-of-turn predictions and line them up with one call.

The worker logs one JSON record per line. The end-of-turn prediction is the debug record with
message "eot prediction", carrying `probability`, `unlikely_threshold`, `endpointing_delay`,
`trigger`, `from_cache`, and the detector (`eou_model`, `eou_provider`). Run the worker with
`--log-level debug` (or `LIVEKIT_LOG_LEVEL=debug`), save the log, then read it here together with
one call's JSON to see the scripted part boundaries, the pause between them, and the commit time.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")

EOT_FIELDS = (
    "probability",
    "unlikely_threshold",
    "endpointing_delay",
    "trigger",
    "from_cache",
    "eou_model",
    "eou_provider",
)


def parse_eot(log_text: str) -> list[dict]:
    """Return the 'eot prediction' debug records, keeping only the fields we analyse.

    Handles both log shapes: pure-JSON lines (worker stdout JSON logger) and plain-text lines
    with an embedded JSON object (the `dev` logger).
    """
    predictions = []
    for line in log_text.splitlines():
        line = ANSI.sub("", line)
        if "eot prediction" not in line:
            continue
        match = re.search(r"\{.*\}", line)
        if match is None:
            continue
        try:
            record = json.loads(match.group(0))
        except ValueError:
            continue
        item = {field: record.get(field) for field in EOT_FIELDS}
        # The model/provider are logged under dotted trace keys, not plain names.
        item["eou_model"] = record.get("lk.eou.model") or item["eou_model"]
        item["eou_provider"] = record.get("lk.eou.provider") or item["eou_provider"]
        predictions.append(item)
    return predictions


def detectors(predictions) -> list[str]:
    return sorted({p["eou_model"] for p in predictions if p.get("eou_model")})


def summarize(call: dict) -> dict:
    """Scripted part boundaries and the commit, from a call JSON."""
    events = call.get("audio_events", [])
    starts = [at for kind, at in events if kind == "scripted_part_start"]
    ends = [at for kind, at in events if kind == "scripted_part_end"]
    line = [at for kind, at in events if kind in ("scripted_line_start", "scripted_line_end")]
    commit = next(
        (
            event["ts"]
            for event in call.get("events", [])
            if event["type"] == "caller_turn_committed"
        ),
        None,
    )
    silences = [round(starts[i + 1] - ends[i], 3) for i in range(min(len(starts) - 1, len(ends)))]
    return {
        "parts": len(starts),
        "line_start": line[0] if line else None,
        "line_end": line[-1] if len(line) > 1 else None,
        "silence_between_parts_s": silences,
        "commit_ts": commit,
        "commit_from_line_start_s": (
            None if commit is None or not line else round(commit - line[0], 3)
        ),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path, help="worker debug log")
    parser.add_argument("call_json", type=Path, help="one call's JSON")
    args = parser.parse_args(argv)
    predictions = parse_eot(args.log.read_text())
    report = summarize(json.loads(args.call_json.read_text()))
    report["detectors"] = detectors(predictions)
    report["eot_predictions"] = predictions
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
