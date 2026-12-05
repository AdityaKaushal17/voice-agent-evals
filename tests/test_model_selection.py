import pytest

from sim.preflight import choose_models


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
