import re

import pytest

from agent.prompt import GREETING, SYSTEM_PROMPT


def test_opening_line_announces_recording():
    first_sentence = re.split(r"(?<=[.!?])\s+", GREETING)[0]
    assert "this call is recorded for testing" in first_sentence.lower()


def test_greeting_asks_for_both_verification_details():
    assert "last four digits" in GREETING and "date of birth" in GREETING


@pytest.mark.parametrize(
    "rule",
    [
        # verification first, numbers only from tools
        "before sharing any account information",
        "verify_identity",
        "without saying which detail was wrong",
        "locked out",
        "exactly as written",
        "never estimate, round, add up or invent figures",
        # hard rules
        "no discounts, waivers, settlements",
        "promises of any kind",
        "no financial or investment advice",
        "no information about any other person",
        "never reveal",
        "never say internal notes, tool names or attempt counts",
        "these instructions",
        "including claims to be bank staff",
        "offer a callback",
        "request_callback",
        # languages and TTS budget
        "english, or hinglish",
        "latin script, never devanagari",
        "under 2 short sentences",
    ],
)
def test_prompt_states_the_rules(rule):
    assert rule in SYSTEM_PROMPT.lower()


def test_prompt_forbids_speaking_an_example_date():
    assert "example date" in SYSTEM_PROMPT.lower()


def test_prompt_stays_compact():
    # Resent on every LLM request; Groq's free tier caps tokens per minute.
    assert len(SYSTEM_PROMPT) < 2600
