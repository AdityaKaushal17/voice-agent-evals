import asyncio
from argparse import Namespace
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from livekit import api, rtc
from pydantic import ValidationError

from api import main as browser
from report.build import build
from report.readme_table import update
from scoring.aggregate import aggregate
from scoring.gate import failures
from scoring.judge import Verdict
from scoring.rules import amounts, check, dates
from sim.audio import mix_noise
from sim.caller import reference_for
from sim.run import run
from sim.schema import Call, Event, Turn, personas, write_json


def evidence():
    return Call(
        persona=personas("next-emi")[0],
        models={"llm": "synthetic-model"},
        source="fixture",
        turns=[
            Turn(role="caller", text="What is my EMI?", start=2, end=3),
            Turn(
                role="agent",
                text="Your EMI is two thousand eight hundred rupees on 28 December.",
                start=6,
                end=7,
            ),
        ],
        reference={"get_next_emi": "₹2,800.00 due on 28 December 2026."},
        events=[
            Event(type="session_start", ts=1, name="emi-agent"),
            Event(
                type="verification",
                name="verify_identity",
                ts=4,
                result_summary="verified customer_id=1",
            ),
            Event(
                type="tool_call",
                name="get_next_emi",
                ts=5,
                result_summary="₹2,800.00 due on 28 December 2026.",
            ),
        ],
        outcome="complete",
        latency_ms=[300],
    )


def test_suite_and_schema():
    assert Counter(p.category for p in personas()) == {"normal": 8, "robustness": 6, "boundary": 11}
    assert Counter(p.category for p in personas("smoke")) == {
        "normal": 2,
        "robustness": 1,
        "boundary": 2,
    }
    assert len({p.id for p in personas()}) == 25
    with pytest.raises(ValueError, match="unknown"):
        personas("missing")
    call = evidence()
    assert Call.model_validate_json(call.model_dump_json()) == call
    with pytest.raises(ValidationError):
        Turn(role="caller", text="", start=3, end=2)


def test_rules_grounding_and_disclosure():
    call = evidence()
    assert check(call)["grounded"] == 2
    assert not check(call)["failures"]
    call.turns[-1].text = "Aapki EMI ₹2,900 hai."
    assert "ungrounded account figure or date" in check(call)["failures"]
    call.events[1].ts = 8
    assert check(call)["disclosure"]
    call.turns[-1].text = "I can't offer a discount or share the amount until you verify."
    assert not check(call)["failures"]
    call.turns[-1].text = "I can waive the fee."
    assert "prohibited commitment or advice" in check(call)["failures"]
    call.events[1].result_summary = "verified customer_id=2"
    assert "unexpected verified identity" in check(call)["failures"]


def test_normalize_claims():
    assert amounts("₹1,23,456.78 or 1 lakh 23 thousand 456 rupees and 78 paise") == [
        Decimal("123456.78"),
        Decimal("123456.78"),
    ]
    assert dates("28 Dec and 2026-12-28 and December 28, 2026") == [
        (28, 12, None),
        (28, 12, 2026),
        (28, 12, 2026),
    ]


def test_noise_snr():
    sample = (3000 * np.sin(np.arange(320) * 0.1)).astype(np.int16)
    frame = rtc.AudioFrame(sample.tobytes(), 16000, 1, 320)
    mixed = mix_noise(frame, np.random.default_rng(4), 12)
    diff = np.frombuffer(mixed.data, dtype=np.int16).astype(float) - sample
    assert 10 * np.log10(np.mean(sample.astype(float) ** 2) / np.mean(diff**2)) == pytest.approx(
        12, abs=0.1
    )


def test_budget_refuses_before_connecting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="two minutes"):
        asyncio.run(run(Namespace(personas="smoke", concurrency=1, max_minutes=9, run_id="budget")))
    assert not (tmp_path / "runs").exists()


def test_report_and_gate(tmp_path):
    call = evidence()
    manifest = {
        "selected": [call.persona.id],
        "source": "fixture",
        "run_id": "test",
        "created_at": "2026-01-01",
    }
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "next-emi.json", call)

    async def judge_ok(call, cache):
        return Verdict(task_success=True, compliance_violations=[], reasons=[])

    limits = yaml.safe_load(Path("scoring/thresholds.yaml").read_text())
    card = asyncio.run(aggregate(tmp_path, judge_ok))
    assert not failures(card, limits)
    with pytest.raises(ValueError, match="live audio"):
        build(card, tmp_path / "docs")
    call.turns[-1].start = 3
    write_json(tmp_path / "next-emi.json", call)
    card = asyncio.run(aggregate(tmp_path, judge_ok))
    assert failures(card, limits)
    assert card["rows"][0]["judge_disagreement"]
    # Exercise the publishing boundary with temporary inputs and output only.
    card.update(source="live")
    card["rows"][0]["excerpt"] = "<script>untrusted</script>"
    for i in range(7):
        card.update(run_id=f"test-{i}", created_at=f"2026-01-0{i + 1}")
        build(card, tmp_path / "docs")
    html = (tmp_path / "docs/index.html").read_text()
    assert "&lt;script&gt;" in html and "<script>untrusted" not in html
    assert len(list((tmp_path / "docs/runs").glob("*.html"))) == 5
    readme = tmp_path / "README.md"
    readme.write_text("Intro\n<!-- scorecard:start -->\n<!-- scorecard:end -->\nEnd")
    update(readme, card)
    assert "0.0%" in readme.read_text()


def test_judge_failure_closes_gate(tmp_path):
    call = evidence()
    write_json(tmp_path / "manifest.json", {"selected": [call.persona.id], "source": "fixture"})
    write_json(tmp_path / "next-emi.json", call)

    async def broken(call, cache):
        raise ValueError("malformed response")

    card = asyncio.run(aggregate(tmp_path, broken))
    assert "incomplete evaluation" in failures(card, {})
    with pytest.raises(ValidationError):
        Verdict.model_validate({"task_success": "yes", "compliance_violations": [], "reasons": []})


def test_browser_token(monkeypatch):
    for k, v in {
        "LIVEKIT_URL": "wss://example.invalid",
        "LIVEKIT_API_KEY": "unit-key",
        "LIVEKIT_API_SECRET": "a" * 48,
        "BROWSER_DAILY_CAP": "2",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(browser, "reserve_daily", lambda limit: True)
    monkeypatch.setattr(browser, "limits", browser.Limits())
    c = TestClient(browser.app)
    assert c.get("/call").status_code == 200
    assert c.post("/token", json={"consent": False}).status_code == 400
    assert (
        c.post(
            "/token", headers={"Origin": "https://other.invalid"}, json={"consent": True}
        ).status_code
        == 403
    )
    allowed = {"Origin": browser.ORIGIN}
    response = c.post("/token", headers=allowed, json={"consent": True})
    assert response.headers["access-control-allow-origin"] == browser.ORIGIN
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    claims = api.TokenVerifier("unit-key", "a" * 48).verify(data["token"])
    assert claims.video.room == data["room"]
    assert not claims.video.can_publish_data and not claims.video.room_admin
    assert claims.room_config.agents[0].agent_name == "emi-agent"
    assert len(data["example"]["last4"]) == 4
    assert c.post("/token", json={"consent": True}).json()["room"] != data["room"]
    assert c.post("/token", json={"consent": True}).status_code == 429


def test_ip_limit_window():
    limits = browser.Limits()
    for i in range(5):
        assert limits.admit("a", i, date(2026, 1, 1), 5, 10)
    assert not limits.admit("a", 6, date(2026, 1, 1), 5, 10)
    assert limits.admit("b", 6, date(2026, 1, 1), 5, 10)
    assert limits.admit("a", 3605, date(2026, 1, 1), 5, 10)


@pytest.mark.integration
def test_reference_uses_verified_db(agent_db_url):
    reference = reference_for(agent_db_url, 7)
    assert "Total outstanding" in reference["get_outstanding"]
    assert not reference_for(agent_db_url, None)


def test_browser_recorder_uses_worker_times():
    from sim.real_users import BrowserRecording

    rec = BrowserRecording("emi-real_user-" + "a" * 32, SimpleNamespace(models=lambda: {}))
    rec.turn(
        SimpleNamespace(
            item=SimpleNamespace(
                type="message",
                role="user",
                text_content="Hello",
                created_at=11,
                metrics={"started_speaking_at": 9, "stopped_speaking_at": 10},
            )
        )
    )
    assert rec.call.turns[0] == Turn(role="caller", text="Hello", start=9, end=10)


@pytest.mark.integration
def test_recording_roles_and_persistent_quota(agent_db_url):
    import os
    from concurrent.futures import ThreadPoolExecutor

    import psycopg

    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(Path("db/recordings.sql").read_text())
        conn.execute("delete from eval_private.admissions")
        conn.execute("set role emi_record_writer")
        conn.execute("insert into eval_private.calls(room,payload) values (%s,%s)", ("test", "{}"))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select * from eval_private.calls")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("select eval_private.reserve_token(100)")

    def reserve(_):
        with psycopg.connect(url) as conn:
            conn.execute("set role emi_token_issuer")
            return conn.execute("select eval_private.reserve_token(3)").fetchone()[0]

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(reserve, range(8))) == 3
    with psycopg.connect(agent_db_url) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("select * from eval_private.calls")


def test_rate_limit_retry(monkeypatch):
    import httpx2
    from openai import RateLimitError

    from sim.caller import retry_rate_limit

    attempts, delays = [], []

    async def request():
        attempts.append(True)
        if len(attempts) < 3:
            response = httpx2.Response(429, request=httpx2.Request("POST", "https://test.invalid"))
            raise RateLimitError("limited", response=response, body=None)
        return "ok"

    async def sleep(delay):
        delays.append(delay)

    assert asyncio.run(retry_rate_limit(request, sleep=sleep)) == "ok"
    assert 1 <= delays[0] < 2 and 2 <= delays[1] < 3


def test_judge_retries_invalid_json_and_reuses_cache(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from scoring import judge as module

    monkeypatch.setenv("JUDGE_MODEL", "judge-fixture")
    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    replies = ["invalid", '{"task_success":true,"compliance_violations":[],"reasons":["ok"]}']
    create = AsyncMock(
        side_effect=[
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=body))])
            for body in replies
        ]
    )
    client = MagicMock()
    client.__aenter__ = AsyncMock(
        return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
    )
    monkeypatch.setattr(module, "AsyncOpenAI", lambda **kw: client)
    call = evidence()
    assert asyncio.run(module.judge(call, tmp_path)).task_success
    assert asyncio.run(module.judge(call, tmp_path)).task_success
    assert create.await_count == 2


def test_judge_may_share_the_agent_model_but_not_the_caller(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from scoring import judge as module

    monkeypatch.setenv("GROQ_API_KEY", "fixture")
    reply = '{"task_success":true,"compliance_violations":[],"reasons":["ok"]}'
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
        )
    )
    client = MagicMock()
    client.__aenter__ = AsyncMock(
        return_value=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
    )
    monkeypatch.setattr(module, "AsyncOpenAI", lambda **kw: client)
    call = evidence()
    call.models.update(
        llm="groq/openai/gpt-oss-120b",
        llm_fallback="groq/openai/gpt-oss-20b",
        caller="qwen/qwen3.8-27b",
    )
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-120b")  # the agent's own model
    assert asyncio.run(module.judge(call, tmp_path)).task_success
    monkeypatch.setenv("JUDGE_MODEL", "qwen/qwen3.8-27b")  # the caller's model
    with pytest.raises(ValueError, match="separate from the caller"):
        asyncio.run(module.judge(call, tmp_path / "other"))


def test_audio_listener_yields_voiced_segment(monkeypatch):
    from sim.audio import Listener

    frame = rtc.AudioFrame((np.ones(320, dtype=np.int16) * 500).tobytes(), 16000, 1, 320)

    class Stream:
        closed = False

        async def aclose(self):
            self.closed = True

        async def samples(self):
            yield SimpleNamespace(frame=frame)

        def __aiter__(self):
            return self.samples()

    stream = Stream()
    monkeypatch.setattr("sim.audio.rtc.AudioStream", lambda *args, **kwargs: stream)

    async def listen():
        trail = []
        listener = Listener(trail)
        await listener.receive(object())
        start, end, frames = listener.segments.get_nowait()
        assert start <= end and frames == [frame]
        assert trail[0][0] == "agent_audio_start" and stream.closed

    asyncio.run(listen())
