"""Build shareable HTML from measured evidence and keep the five most recent runs."""

import argparse
import json
import os
import re
from html import escape
from pathlib import Path

STYLE = """
:root{font:16px/1.55 'DM Sans',system-ui,sans-serif;color:#182f31;background:#f3f6f1}
*{box-sizing:border-box}body{margin:0}main{max-width:1040px;margin:4vh auto;padding:24px}
h1{font-size:clamp(2.2rem,7vw,4.7rem);line-height:1.04;letter-spacing:-.06em;margin:1.2rem 0}
h2{margin-top:2rem}a{color:#165e55}section{display:flex;gap:.75rem;flex-wrap:wrap}
article{background:white;padding:1rem 1.3rem;border-radius:8px;min-width:140px}
article strong{font-size:1.6rem;display:block}
table{border-collapse:collapse;width:100%;background:white}
td,th{text-align:left;padding:.65rem;border-bottom:1px solid #d7ded7}small{color:#526564}
.scroll{overflow-x:auto}blockquote{margin-left:0;padding-left:1rem;border-left:3px solid #93aaa0}
"""


def h(value):
    return escape(str(value), quote=True)


def metric(value, unit=""):
    if value is None:
        return "Unmeasured"
    if unit == "%":
        return f"{value:.1%}"
    return f"{value:,.0f}{unit}"


def page(body):
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>EMI voice evals</title>'
        f"<style>{STYLE}</style><main>{body}</main></html>"
    )


def build(card, dest, real=None):
    if card["source"] != "live":
        raise ValueError("publish only synthetic calls recorded on live audio")
    if real and real["source"] != "real_user":
        raise ValueError("expected a separate real-user scorecard")
    run_id = card["run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("invalid run ID")
    history = dest / "runs"
    history.mkdir(exist_ok=True, parents=True)
    metrics = card["metrics"]
    tiles = "".join(
        f"<article>{label}<strong>{metric(metrics[key], unit)}</strong></article>"
        for label, key, unit in [
            ("Calls", "calls", ""),
            ("Task success", "task_success", "%"),
            ("Grounding", "grounding", "%"),
            ("Compliance violations", "compliance_violations", ""),
            ("Response p95", "latency_p95_ms", " ms"),
            ("Barge-in p95", "barge_in_p95_ms", " ms"),
            ("Figures misheard by caller STT (not gated)", "stt_mismatch", ""),
        ]
        if key in metrics
    )

    def timing_value(value):
        """Measured zero prints 0; no evidence at all is unavailable, not a zero."""
        return "Unavailable" if value is None else f"{value:,.0f}"

    if "premature_commits" in metrics:
        tiles += "".join(
            f"<article>{label}<strong>{timing_value(metrics[key])}</strong></article>"
            for label, key in [
                ("Premature commits", "premature_commits"),
                ("Talk-overs", "talk_overs"),
                ("Inconclusive timing", "inconclusive_lines"),
            ]
        )
        tiles += (
            "<article>Calls with timing<strong>"
            f"{metrics.get('timing_calls', 0)}/{metrics['calls']}</strong></article>"
        )
    sources = {"agent_text": "agent text", "caller_stt": "caller STT"}

    def mismatch_cell(r):
        if r.get("stt_mismatch") is None:
            return "n/a"
        listed = ", ".join(r.get("stt_mismatches", []))
        return f"{r['stt_mismatch']}" + (f" ({h(listed)})" if listed else "")

    def timing_cell(r):
        timing = r.get("timing")
        if timing is None:
            return "unavailable"
        text = f"{timing['premature_commits']} premature / {timing['talk_overs']} talk-over"
        if timing["inconclusive_lines"]:
            text += f" / {timing['inconclusive_lines']} inconclusive"
        return text

    rows = "".join(
        f"<tr><td>{h(r['id'])}</td><td>{h(r['category'])}</td><td>"
        + ("Pass" if r["success"] else "Fail")
        + f"</td><td>{h(sources.get(r.get('grounding_source'), 'n/a'))}</td>"
        + f"<td>{mismatch_cell(r)}</td><td>{h(timing_cell(r))}</td></tr>"
        for r in card["rows"]
    )
    issues = "".join(
        f"<h3>{h(r['id'])}</h3><p>{h(', '.join(r['failures']))}</p>"
        f"<blockquote>{h(r['excerpt'])}</blockquote>"
        for r in card["rows"]
        if r["failures"]
    )
    models = sorted({str(v) for row in card["rows"] for v in row["models"].values()})
    if card.get("judge_model"):
        models.append("Judge: " + card["judge_model"])
    body = (
        f"<h1>EMI voice evals</h1><p>{h(card['created_at'])} · {h(run_id)}</p>"
        f"<section>{tiles}</section><p><small>{h(', '.join(models))}</small></p>"
        f"<h2>Caller scenarios</h2><div class='scroll'><table><tr><th>Persona</th><th>Suite</th>"
        f"<th>Result</th><th>Figures checked in</th><th>STT figure mismatches</th>"
        f"<th>Timing (caller send window)</th></tr>"
        f"{rows}</table></div><p><small>Figures are checked in the agent's own text; the "
        f"caller's speech-to-text is the fallback when that is missing. STT figure mismatches "
        f"are figures the caller's transcript got wrong; they are reported, not gated. Timing is "
        f"the caller's send window (sender-side): it cannot establish when the worker received "
        f"the final audio frame. A line with no evidence reads 'unavailable' (not a measured "
        f"zero); a measured zero reads '0 premature / 0 talk-over', and inconclusive timing is "
        f"counted per line in the tile above.</small>"
        f"</p><h2>Failures</h2>"
        f"{issues or '<p>None recorded.</p>'}"
        "<h2>Real users</h2>"
    )
    body += (
        f"<p>{real['metrics']['calls']} consented calls · "
        f"{metric(real['metrics']['task_success'], '%')} task success.</p>"
        if real
        else "<p>No consented tester results published.</p>"
    )
    (history / (run_id + ".html")).write_text(page(body))
    index = history / "index.json"
    entries = json.loads(index.read_text()) if index.exists() else []
    entries = [e for e in entries if e["id"] != run_id]
    entries.append({"id": run_id, "date": card["created_at"], "calls": metrics["calls"]})
    entries.sort(key=lambda e: e["date"], reverse=True)
    for old in entries[5:]:
        (history / (old["id"] + ".html")).unlink(missing_ok=True)
    entries = entries[:5]
    index.write_text(json.dumps(entries, indent=2) + "\n")
    links = "".join(
        f'<li><a href="runs/{h(e["id"])}.html">{h(e["date"])}</a> · {e["calls"]} calls</li>'
        for e in entries
    )
    (dest / "index.html").write_text(
        page(
            body + f"<h2>Run history</h2><ul>{links}</ul>"
            '<p><a href="call.html">Call the test helpline</a></p>'
        )
    )
    if os.getenv("PUBLIC_API_BASE"):
        (dest / "config.json").write_text(
            json.dumps({"apiBase": os.environ["PUBLIC_API_BASE"].rstrip("/")}) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("docs"))
    parser.add_argument("--real-scorecard", type=Path)
    args = parser.parse_args()
    build(
        json.loads(args.scorecard.read_text()),
        args.dest,
        json.loads(args.real_scorecard.read_text()) if args.real_scorecard else None,
    )
