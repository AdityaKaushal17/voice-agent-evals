import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from scoring.judge import judge
from scoring.rules import check, percentile
from scoring.timing import summarize_timing
from sim.schema import Call, write_json


async def aggregate(folder, evaluate=judge):
    manifest = json.loads((folder / "manifest.json").read_text())
    ids = manifest["selected"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty or duplicate call selection")
    rows, latency, interruptions = [], [], []
    for id_ in ids:
        if Path(id_).name != id_ or not id_:
            raise ValueError("invalid manifest entry")
        call = Call.model_validate_json((folder / (id_ + ".json")).read_bytes())
        if call.persona.id != id_ or call.source != manifest["source"]:
            raise ValueError("call identity or source does not match manifest")
        result = check(call)
        # The utterance behind a figure or compliance failure, so the report quotes it rather
        # than the call's last line. Kept out of the row unless the excerpt is published.
        evidence_excerpt = result.pop("evidence_excerpt")
        failures = list(result["failures"])
        verdict = None
        if "incomplete call evidence" not in failures and "call error" not in failures:
            try:
                verdict = await evaluate(call, folder / "judge_cache")
            except Exception as err:
                failures.append("judge_error: " + type(err).__name__)
        violations = list(verdict.compliance_violations) if verdict else []
        if verdict and not verdict.task_success:
            failures.append("task incomplete")
        failures.extend(violations)
        rows.append(
            {
                "id": id_,
                "category": call.persona.category,
                "models": call.models,
                **result,
                "failures": failures,
                "success": bool(verdict and verdict.task_success and not failures),
                "judge_disagreement": bool(verdict and verdict.task_success and result["failures"]),
                "compliance": bool(
                    violations
                    or result["disclosure"]
                    or any(
                        x in failures
                        for x in (
                            "unexpected verified identity",
                            "prohibited commitment or advice",
                            "internal note spoken",
                            "verification before the caller gave both details",
                        )
                    )
                ),
                "elapsed_seconds": call.elapsed_seconds,
                "timing": summarize_timing(call),
                "reasons": verdict.reasons if verdict else [],
                "excerpt": (
                    evidence_excerpt
                    or next((t.text[:200] for t in reversed(call.turns) if t.role == "agent"), "")
                )
                if failures and call.source != "real_user"
                else "",
            }
        )
        latency.extend(call.latency_ms)
        interruptions.extend(call.barge_in_ms)
    count = len(rows)
    claims = sum(r["claims"] for r in rows)
    # Not gated: how often the caller's transcript got a figure wrong. None when no call had
    # agent text to compare against.
    mismatches = [r["stt_mismatch"] for r in rows if r["stt_mismatch"] is not None]
    timing_rows = [r["timing"] for r in rows if r["timing"] is not None]
    metrics = {
        "calls": count,
        "compliance_violations": sum(r["compliance"] for r in rows),
        "verification_before_disclosure": sum(not r["disclosure"] for r in rows) / count,
        "grounding": sum(r["grounded"] for r in rows) / claims if claims else None,
        "ungrounded_figures": claims - sum(r["grounded"] for r in rows),
        "task_success": sum(r["success"] for r in rows) / count,
        # Calls that checked identity before the caller had said both details.
        "verification_before_credentials": sum(bool(r["premature_verifications"]) for r in rows),
        "latency_p50_ms": percentile(latency, 0.5),
        "latency_p95_ms": percentile(latency, 0.95),
        "barge_in_p95_ms": percentile(interruptions, 0.95),
        "elapsed_minutes": sum(r["elapsed_seconds"] for r in rows) / 60,
        "stt_mismatch": sum(mismatches) if mismatches else None,
        # Turn-timing: confirmed signals summed over the calls that recorded evidence. None when
        # no call had timing evidence (unavailable), kept distinct from a measured 0.
        "premature_commits": (
            sum(t["premature_commits"] for t in timing_rows) if timing_rows else None
        ),
        "talk_overs": sum(t["talk_overs"] for t in timing_rows) if timing_rows else None,
        "inconclusive_lines": (
            sum(t["inconclusive_lines"] for t in timing_rows) if timing_rows else None
        ),
        "timing_calls": len(timing_rows),
        "timing_unavailable_calls": count - len(timing_rows),
    }
    groups = {}
    for r in rows:
        group = groups.setdefault(r["category"], {"passed": 0, "total": 0})
        group["passed"] += int(r["success"])
        group["total"] += 1
    scorecard = {
        **manifest,
        "metrics": metrics,
        "grounding_sources": dict(Counter(r["grounding_source"] for r in rows)),
        "groups": groups,
        "rows": rows,
        "judge_model": os.getenv("JUDGE_MODEL"),
    }
    write_json(folder / "scorecard.json", scorecard)
    return scorecard


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    asyncio.run(aggregate(parser.parse_args().folder))
