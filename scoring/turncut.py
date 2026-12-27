"""Turn-cut gate for scripted timing runs (see docs/release-test-plan.md).

One scripted line is judged on its own: the delay is the seconds from that line's end to the
first worker commit at or after it, so a later line's commit cannot stand in for a missing one.

The gate is absolute, not a comparison: a gated case fails on an early cut, a talk-over, a line
without a definite verdict, a missing value, or a delay above the ceiling set in the case file
before any run. Comparisons of two settings cannot catch a fault that both share.
"""

import argparse
import json
from pathlib import Path

import yaml

from scoring.timing import call_timing_flags, identity_window_verdict

CASES = Path(__file__).with_name("turncut_cases.yaml")


def cases(path: Path = CASES) -> list[dict]:
    """The scripted cases: exact text, pause lengths, ceiling and whether the case is gated."""
    return yaml.safe_load(path.read_text())["cases"]


def turns_for(case: dict) -> list[dict]:
    """The case as SIM_SCRIPTED_TURNS expects it: [{"parts": [[text, pause_ms], ...]}, ...]."""
    return [
        {"parts": [[text, int(pause)] for text, pause in turn["parts"]]} for turn in case["turns"]
    ]


def commits(call: dict) -> list[float]:
    """The worker's caller_turn_committed times on the simulator clock, sorted.

    `received_at` is on the same clock as the sender-side `line_end`; the worker `ts` is used
    only when `received_at` is absent.
    """
    out = []
    for event in call.get("events", []):
        if event.get("type") != "caller_turn_committed":
            continue
        ts = event.get("received_at")
        ts = event.get("ts") if ts is None else ts
        if ts is not None:
            out.append(ts)
    return sorted(out)


def line_records(call: dict) -> list[dict]:
    """One record per scripted line, each measured from its own end.

    A line with no commit at or after its end has no delay (None) and is not a pass: "not early"
    because no commit was seen is missing evidence, not a measurement.
    """
    ends = commits(call)
    records = []
    for index, entry in enumerate(call.get("timing") or []):
        line_end = entry.get("line_end")
        after = [ts for ts in ends if line_end is not None and ts >= line_end]
        commit = after[0] if after else None
        records.append(
            {
                "index": index,
                "early": entry.get("premature_commit"),
                "talk_over": entry.get("talk_over"),
                "inconclusive": bool(entry.get("inconclusive")),
                "commit_after_end": commit is not None,
                "delay_s": None if commit is None else round(commit - line_end, 3),
            }
        )
    return records


def verdict(records: list[dict], plan: list[dict]) -> dict:
    """FAIL on any early cut, talk-over, undecided line, missing case or over-ceiling delay."""
    failures: list[str] = []
    by_id = {case["id"]: case for case in plan}
    seen = {record["case"] for record in records}
    for case_id in by_id:
        if case_id not in seen:
            failures.append(f"{case_id}: planned call missing")
    for record in records:
        case = by_id.get(record["case"])
        if case is None:
            failures.append(f"{record['case']}: not in the case file")
            continue
        if not case.get("gated", True):
            continue
        name = record["case"]
        if record["early"] is True:
            failures.append(f"{name}: early cut")
        elif record["early"] is None:
            failures.append(f"{name}: no definite verdict on an early cut")
        if record["talk_over"] is True:
            failures.append(f"{name}: talk-over")
        elif record["talk_over"] is None:
            failures.append(f"{name}: no definite verdict on a talk-over")
        if not record["commit_after_end"]:
            failures.append(f"{name}: no commit seen after the line end")
        ceiling = line_ceiling(case, record.get("line", 0))
        if record["delay_s"] is None:
            failures.append(f"{name}: delay not measured")
        elif ceiling is not None and record["delay_s"] > ceiling:
            failures.append(f"{name}: delay {record['delay_s']}s above ceiling {ceiling}s")
    return {"verdict": "FAIL" if failures else "PASS", "failures": failures}


def line_ceiling(case: dict, line: int) -> float | None:
    """The ceiling for one line of a case; None means reported only.

    Ceilings are per line: in a two-line case the first line can run before verification (4.0 s)
    while a later line runs after the restore (2.0 s).
    """
    turns = case.get("turns") or []
    return turns[line].get("ceiling_s") if line < len(turns) else None


def table(records: list[dict], plan: list[dict]) -> str:
    """A markdown table of the per-line evidence, one row per case."""
    by_id = {case["id"]: case for case in plan}
    lines = [
        "| Case | Early cut | Talk-over | Commit after line end | Seconds line end -> commit "
        "| Ceiling (s) |",
        "|---|---|---|---|---:|---:|",
    ]
    for record in records:
        case = by_id.get(record["case"], {})
        ceiling = line_ceiling(case, record.get("line", 0))
        mark = "reported" if not case.get("gated", True) else ("-" if ceiling is None else ceiling)
        lines.append(
            f"| {record['case']} | {_flag(record['early'])} | {_flag(record['talk_over'])} | "
            f"{'yes' if record['commit_after_end'] else 'no'} | "
            f"{'-' if record['delay_s'] is None else record['delay_s']} | {mark} |"
        )
    return "\n".join(lines)


def _flag(value) -> str:
    return "unknown" if value is None else ("yes" if value else "no")


def read_run(run_dir: Path) -> dict:
    """The call JSON of a run directory (the first non-manifest *.json)."""
    paths = [p for p in sorted(run_dir.glob("*.json")) if p.name != "manifest.json"]
    if len(paths) != 1:
        raise ValueError(f"{run_dir}: expected exactly one call JSON, found {len(paths)}")
    return json.loads(paths[0].read_text())


def gate_cli(results: Path) -> int:
    payload = json.loads(results.read_text())
    result = verdict(payload["records"], cases())
    print(table(payload["records"], cases()))
    print()
    print(result["verdict"])
    for failure in result["failures"]:
        print(" -", failure)
    return 0 if result["verdict"] == "PASS" else 1


def identity_window_cli(current: list[str], fixed: list[str]) -> int:
    result = identity_window_verdict(
        [call_timing_flags(read_run(Path(p))) for p in current],
        [call_timing_flags(read_run(Path(p))) for p in fixed],
    )
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "PASS" else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="turn-cut gate over a turncut results JSON")
    gate.add_argument("results", type=Path)

    window = sub.add_parser(
        "identity-window", help="identity_window_verdict over two arms of five runs"
    )
    window.add_argument("--current", nargs=5, required=True, metavar="RUN_DIR")
    window.add_argument("--fixed", nargs=5, required=True, metavar="RUN_DIR")

    args = parser.parse_args()
    if args.command == "gate":
        raise SystemExit(gate_cli(args.results))
    raise SystemExit(identity_window_cli(args.current, args.fixed))


if __name__ == "__main__":
    main()
