import pytest

from sim.preflight import choose_models, credentials


def test_caller_and_judge_use_distinct_catalog_models():
    assert choose_models({"llama-3.1-8b-instant", "llama-3.3-70b-versatile"}) == (
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
    )


@pytest.mark.parametrize(
    "caller,judge", [("openai/gpt-oss-20b", "b"), ("a", "a"), ("missing", "b")]
)
def test_conflicting_and_unavailable_overrides(caller, judge):
    with pytest.raises(ValueError):
        choose_models({"a", "b", "openai/gpt-oss-20b"}, caller, judge)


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
