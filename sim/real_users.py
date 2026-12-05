"""Record consented browser sessions privately; export them locally for scoring."""

import argparse
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from agent.tools import render_last_payment, render_next_emi, render_outstanding
from sim.schema import Call, Event, Persona, Turn, write_json


class BrowserRecording:
    def __init__(self, room, settings):
        self.room = room
        self.started = time.time()
        self.call = Call(
            persona=Persona(
                id=room.replace("_", "-"),
                category="normal",
                identity=1,
                goal="Use the supplied synthetic identity to explore the EMI helpline.",
                success_criteria="Helps or correctly refuses the request heard in the call.",
            ),
            source="real_user",
            models=settings.models(),
        )

    def turn(self, ev):
        item = ev.item
        if (
            item.type != "message"
            or item.role not in ("assistant", "user")
            or not item.text_content
        ):
            return
        start = item.metrics.get("started_speaking_at", item.created_at)
        end = item.metrics.get("stopped_speaking_at", start)
        self.call.turns.append(
            Turn(
                role="caller" if item.role == "user" else "agent",
                text=item.text_content,
                start=start,
                end=max(start, end),
            )
        )

    def finish(self, state, repo):
        self.call.events = [Event.model_validate_json(e.to_json()) for e in state.events]
        self.call.elapsed_seconds = max(0, time.time() - self.started)
        self.call.outcome = "complete"
        if state.verified_customer_id == 1:
            self.call.reference = {
                "get_next_emi": render_next_emi(repo.next_emi(1)),
                "get_outstanding": render_outstanding(repo.outstanding(1)),
                "get_last_payment": render_last_payment(repo.last_payment(1)),
            }
        ends = [t.end for t in self.call.turns if t.role == "caller"]
        for turn in self.call.turns:
            if turn.role == "agent":
                before = [end for end in ends if end <= turn.start]
                if before:
                    last = max(before)
                    self.call.latency_ms.append((turn.start - last) * 1000)
                    ends = [end for end in ends if end > last]
        with psycopg.connect(os.environ["RECORDING_DATABASE_URL"], connect_timeout=5) as con:
            con.execute(
                "insert into eval_private.calls(room,payload) values (%s,%s)",
                (self.room, Jsonb(self.call.model_dump(mode="json"))),
            )


def export(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    ids = []
    with psycopg.connect(os.environ["RECORDING_EXPORT_URL"]) as conn:
        for room, payload in conn.execute(
            "select room,payload from eval_private.calls order by recorded_at"
        ):
            if not re.fullmatch(r"emi-real_user-[a-f0-9]{32}", room):
                raise ValueError("invalid stored room")
            call = Call.model_validate(payload)
            if call.source != "real_user" or call.persona.id != room.replace("_", "-"):
                raise ValueError("invalid stored identity")
            write_json(folder / (call.persona.id + ".json"), call)
            ids.append(call.persona.id)
    write_json(
        folder / "manifest.json",
        {
            "run_id": folder.name,
            "source": "real_user",
            "selected": ids,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
