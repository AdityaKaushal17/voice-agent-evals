import argparse
import json
from pathlib import Path

import yaml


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
        if value is None or (
            value > limit
            if key in ("compliance_violations", "verification_before_credentials", "latency_p95_ms")
            else value < limit
        ):
            errors.append(f"{key}={value}, threshold={limit}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scorecard", type=Path)
    args = parser.parse_args()
    errors = failures(
        json.loads(args.scorecard.read_text()),
        yaml.safe_load(Path(__file__).with_name("thresholds.yaml").read_text()),
    )
    print("\n".join(errors) if errors else "Quality gate passed")
    raise SystemExit(bool(errors))
