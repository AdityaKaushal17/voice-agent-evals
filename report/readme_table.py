import argparse
import json
from pathlib import Path

from report.build import metric


def update(path, card):
    if card["source"] != "live":
        raise ValueError("README metrics require live calls")
    start, end = "<!-- scorecard:start -->", "<!-- scorecard:end -->"
    before, rest = path.read_text().split(start)
    _, after = rest.split(end)
    values = card["metrics"]
    table = (
        "| Calls | Task success | Grounding | Compliance violations | Response p95 |\n"
        "|---:|---:|---:|---:|---:|\n"
        f"| {values['calls']} | {metric(values['task_success'], '%')} | "
        f"{metric(values['grounding'], '%')} | {values['compliance_violations']} | "
        f"{metric(values['latency_p95_ms'], ' ms')} |"
    )
    path.write_text(before + start + "\n\n" + table + "\n\n" + end + after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    update(args.readme, json.loads(args.scorecard.read_text()))
