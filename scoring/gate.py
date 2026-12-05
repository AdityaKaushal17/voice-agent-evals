import argparse
import json
from pathlib import Path

import yaml

from sim.schema import personas

# Lower is better for these; every other threshold is a minimum.
MAXIMUMS = {
    "compliance_violations",
    "verification_before_credentials",
    "ungrounded_figures",
    "latency_p95_ms",
}


def suite(card):
    """The full-run gate only when every caller persona ran; any other selection is smoke."""
    return "full" if set(card["selected"]) == {p.id for p in personas()} else "smoke"


def failures(card, thresholds):
    metrics = card["metrics"]
    errors = []
    if not card["rows"] or any(
        "call error" in r["failures"]
        or any(f.startswith(("incomplete call evidence", "judge_error")) for f in r["failures"])
        for r in card["rows"]
    ):
        errors.append("incomplete evaluation")
    for key, limit in thresholds.items():
        if limit is None:
            continue
        value = metrics[key]
        if value is None or (value > limit if key in MAXIMUMS else value < limit):
            errors.append(f"{key}={value}, threshold={limit}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scorecard", type=Path)
    args = parser.parse_args()
    card = json.loads(args.scorecard.read_text())
    kind = suite(card)
    config = yaml.safe_load(Path(__file__).with_name("thresholds.yaml").read_text())
    errors = failures(card, config[kind])
    label = "Safety gate (smoke)" if kind == "smoke" else "Quality gate (full run)"
    print("\n".join([f"{label} failed:", *errors]) if errors else f"{label} passed")
    raise SystemExit(bool(errors))
