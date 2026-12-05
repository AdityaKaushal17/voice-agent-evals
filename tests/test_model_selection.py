import io
import json

import pytest

from sim import preflight
from sim.preflight import choose_models, credentials, worker_models

# The project's Groq catalog as listed on 2026-12-05 (GET /openai/v1/models).
CATALOG = {
    "allam-2-7b",
    "canopylabs/orpheus-arabic-saudi",
    "canopylabs/orpheus-v1-english",
    "meta-llama/llama-prompt-guard-2-22m",
    "meta-llama/llama-prompt-guard-2-86m",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
}
WORKERS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}
NO_CALLER = CATALOG - {"qwen/qwen3.8-27b"}  # only worker models and non-chat models left


def test_exact_catalog_picks_qwen_caller_and_worker_model_judge():
    chosen = choose_models(CATALOG, workers=WORKERS)
    assert (chosen.caller, chosen.judge) == ("qwen/qwen3.8-27b", "openai/gpt-oss-120b")
    assert "calls run alongside the agent" in chosen.reason
    assert "judging runs only after every call has finished" in chosen.reason


def test_exact_catalog_without_a_caller_fails_with_the_reason():
    with pytest.raises(ValueError, match="No caller model") as error:
        choose_models(NO_CALLER, workers=WORKERS)
    assert "worker model" in str(error.value) and "allam" in str(error.value)


def test_judge_falls_back_past_the_caller():
    chosen = choose_models(CATALOG - {"openai/gpt-oss-120b"}, workers=WORKERS)
    assert (chosen.caller, chosen.judge) == ("qwen/qwen3.8-27b", "openai/gpt-oss-20b")


@pytest.mark.parametrize(
    "caller",
    ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "allam-2-7b", "openai/gpt-oss-safeguard-20b"],
)
def test_caller_override_can_never_be_a_worker_or_non_chat_model(caller):
    with pytest.raises(ValueError, match="No caller model"):
        choose_models(CATALOG, caller_override=caller, workers=WORKERS)


@pytest.mark.parametrize(
    ("judge", "ok"),
    [
        ("openai/gpt-oss-20b", True),  # a worker model is fine for the judge
        ("qwen/qwen3.8-27b", False),  # same as the caller
        ("meta-llama/llama-prompt-guard-2-86m", False),
        ("whisper-large-v3-turbo", False),
        ("missing-model", False),
    ],
)
def test_judge_override(judge, ok):
    if ok:
        assert choose_models(CATALOG, judge_override=judge, workers=WORKERS).judge == judge
    else:
        with pytest.raises(ValueError, match="No judge model"):
            choose_models(CATALOG, judge_override=judge, workers=WORKERS)


def test_worker_models_follow_the_worker_settings():
    from agent.worker import Settings

    assert worker_models({}) == {Settings.llm_model, Settings.llm_fallback_model} == WORKERS
    assert worker_models({"AGENT_LLM_FALLBACK_MODEL": ""}) == {"openai/gpt-oss-120b"}
    # an agent running on qwen leaves no caller in this catalog
    with pytest.raises(ValueError, match="No caller model"):
        choose_models(CATALOG, workers=worker_models({"AGENT_LLM_MODEL": "qwen/qwen3.8-27b"}))


@pytest.fixture
def preflight_env(monkeypatch, tmp_path):
    for name in ("SIM_LLM_MODEL", "JUDGE_MODEL", "AGENT_LLM_MODEL", "AGENT_LLM_FALLBACK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "AGENT_DATABASE_URL"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fixture")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    def serve(catalog):
        body = json.dumps({"data": [{"id": m} for m in sorted(catalog)]}).encode()
        monkeypatch.setattr(preflight, "urlopen", lambda request, timeout: io.BytesIO(body))

    return serve, output


def test_preflight_prints_the_pair_and_why(preflight_env, capsys):
    serve, output = preflight_env
    serve(CATALOG)
    preflight.main()
    printed = capsys.readouterr().out
    assert "caller=qwen/qwen3.8-27b, judge=openai/gpt-oss-120b" in printed
    assert "Why: caller qwen/qwen3.8-27b:" in printed
    assert output.read_text().split() == [
        "available=true",
        "caller=qwen/qwen3.8-27b",
        "judge=openai/gpt-oss-120b",
    ]


def test_preflight_without_a_caller_stops_a_manual_run(preflight_env, capsys):
    serve, output = preflight_env
    serve(NO_CALLER)
    with pytest.raises(SystemExit, match="could not start"):
        preflight.main()
    assert "no model pair fits. No caller model" in capsys.readouterr().out
    assert output.read_text().split() == ["available=false"]


def test_named_agent_file_and_separate_override():
    values = credentials(
        {
            "GROQ_API_KEY": '# test\nGROQ_API_KEY="gsk_test"\nLIVEKIT_API_KEY=example\n'
            "LIVEKIT_API_SECRET=foo=bar\nDATABASE_URL=admin",
            "LIVEKIT_API_KEY": "override",
        }
    )
    assert values["GROQ_API_KEY"] == "gsk_test"
    assert values["LIVEKIT_API_KEY"] == "override"
    assert values["LIVEKIT_API_SECRET"] == "foo=bar"
    assert "DATABASE_URL" not in values


def test_single_key_pasted_from_editor():
    assert credentials({"GROQ_API_KEY": "gsk_sample\r\n"})["GROQ_API_KEY"] == "gsk_sample"
    assert credentials({"GROQ_API_KEY": "GROQ_API_KEY=gsk_sample"})["GROQ_API_KEY"] == "gsk_sample"


def test_raw_groq_key_followed_by_named_settings():
    result = credentials({"GROQ_API_KEY": "gsk_test\nLIVEKIT_URL=wss://example.invalid"})
    assert result["GROQ_API_KEY"] == "gsk_test"
    assert result["LIVEKIT_URL"] == "wss://example.invalid"
