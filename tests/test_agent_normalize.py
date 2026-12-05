import asyncio
import datetime as dt
from decimal import Decimal

import pytest

from agent.normalize import (
    amount_to_speech,
    format_date,
    format_inr,
    normalize_last4,
    parse_dob,
    speak_amounts,
    speak_text,
    spoken_dates,
    spoken_last4s,
)

TODAY = dt.date(2026, 11, 28)
MARCH_12_1990 = dt.date(1990, 3, 12)


@pytest.mark.parametrize(
    "spoken",
    [
        "12 March 1990",
        "12/03/1990",
        "12-03-1990",
        "12.03.1990",
        "12/3/90",
        "1990-03-12",
        "12th March 1990",
        "the 12th of March, 1990",
        "March 12, 1990",
        "12 Mar 1990",
        "12-Mar-1990",
        "12031990",
        "19900312",
        "12 3 1990",
        "twelve March nineteen ninety",
        "twelfth of March nineteen ninety",
        "March twelfth, nineteen ninety",
        "my date of birth is 12 March 1990",
    ],
)
def test_parse_dob_spoken_forms(spoken):
    assert parse_dob(spoken, today=TODAY) == MARCH_12_1990


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("03/12/1990", dt.date(1990, 12, 3)),  # day first, Indian convention
        ("5/6/2003", dt.date(2003, 6, 5)),
        ("05/06/03", dt.date(2003, 6, 5)),  # 2-digit year: not in the future -> 2003
        ("12/03/27", dt.date(1927, 3, 12)),  # 2027 would be in the future -> 1927
        ("first January two thousand three", dt.date(2003, 1, 1)),
        ("twenty first June nineteen eighty five", dt.date(1985, 6, 21)),
        ("thirty first December two thousand and one", dt.date(2001, 12, 31)),
        ("7 July nineteen oh five", dt.date(1905, 7, 7)),
    ],
)
def test_parse_dob_more_forms(spoken, expected):
    assert parse_dob(spoken, today=TODAY) == expected


@pytest.mark.parametrize(
    "bad",
    ["", "I don't remember", "1990", "12 March", "31 February 1990", "12 March 2090", "99/99/1990"],
)
def test_parse_dob_rejects_unusable(bad):
    assert parse_dob(bad, today=TODAY) is None


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("4567", "4567"),
        ("4 5 6 7", "4567"),
        ("45-67", "4567"),
        ("four five six seven", "4567"),
        ("double five six seven", "5567"),
        ("double 5 6 7", "5567"),
        ("oh one two three", "0123"),
        ("char paanch chhe saat", "4567"),  # Hindi digit words
        ("last four digits are 4567", "4567"),
        ("4567 are my last four", "4567"),
        ("my number is 98765 43210", "3210"),  # full number -> last four
    ],
)
def test_normalize_last4(spoken, expected):
    assert normalize_last4(spoken) == expected


@pytest.mark.parametrize("bad", ["", "123", "one two three", "I forgot"])
def test_normalize_last4_rejects_short(bad):
    assert normalize_last4(bad) is None


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (Decimal("0"), "₹0.00"),
        (Decimal("5"), "₹5.00"),
        (Decimal("999.5"), "₹999.50"),
        (Decimal("1000"), "₹1,000.00"),
        (Decimal("2833.33"), "₹2,833.33"),
        (Decimal("12345.6"), "₹12,345.60"),
        (Decimal("123456.78"), "₹1,23,456.78"),
        (Decimal("1234567"), "₹12,34,567.00"),
        (Decimal("12345678.9"), "₹1,23,45,678.90"),
        (Decimal("0.005"), "₹0.01"),  # half-up rounding
        (2833.33, "₹2,833.33"),
        ("-1500", "-₹1,500.00"),
    ],
)
def test_format_inr_indian_grouping(amount, expected):
    assert format_inr(amount) == expected


def test_format_date():
    assert format_date(dt.date(2026, 12, 28)) == "28 December 2026"
    assert format_date(dt.date(2026, 3, 1)) == "1 March 2026"


@pytest.mark.parametrize(
    ("rupees", "paise", "expected"),
    [
        (2833, 33, "2 thousand 833 rupees and 33 paise"),
        (123456, 78, "1 lakh 23 thousand 456 rupees and 78 paise"),
        (12345678, 90, "1 crore 23 lakh 45 thousand 678 rupees and 90 paise"),
        (10_000_000, 0, "1 crore rupees"),
        (420, 0, "420 rupees"),
        (1, 0, "1 rupee"),
        (0, 50, "50 paise"),
        (0, 1, "1 paisa"),
        (0, 0, "zero rupees"),
    ],
)
def test_amount_to_speech(rupees, paise, expected):
    assert amount_to_speech(rupees, paise) == expected


def test_speak_text_rewrites_only_amounts():
    text = (
        "Your EMI of ₹2,833.33 is due on 28 December 2026. "
        "Penalty: Rs. 420.00, total INR 1,23,456.78."
    )
    assert speak_text(text) == (
        "Your EMI of 2 thousand 833 rupees and 33 paise is due on 28 December 2026. "
        "Penalty: 420 rupees, total 1 lakh 23 thousand 456 rupees and 78 paise."
    )
    assert speak_text("No amounts here, 12 March.") == "No amounts here, 12 March."


async def _collect(chunks):
    async def gen():
        for c in chunks:
            yield c

    return [c async for c in speak_amounts(gen())]


def test_speak_amounts_handles_amounts_split_across_chunks():
    chunks = ["Your next EMI of ₹2,8", "33", ".", "33 is due on 28 Dec", "ember 2026."]
    out = asyncio.run(_collect(chunks))
    assert "".join(out) == speak_text("".join(chunks))
    assert "2 thousand 833 rupees and 33 paise" in "".join(out)


def test_speak_amounts_does_not_hold_back_plain_text():
    chunks = ["Hello there, ", "how can ", "I help?"]
    out = asyncio.run(_collect(chunks))
    assert out[:2] == ["Hello there, ", "how can "]  # flushed as they arrive
    assert "".join(out) == "".join(chunks)


@pytest.mark.parametrize(
    "said, last4s",
    [
        ("The last four are 4394 and my date of birth is 20 December 1978", {"4394"}),
        ("4394 20 December 1978", {"4394"}),  # run together with the date
        ("four three nine four", {"4394"}),
        ("43 94", {"4394"}),
        ("4, 3, 9, 4", {"4394"}),
        ("double five six seven", {"5567"}),
        ("char teen nau char", {"4394"}),
        ("born 20/12/1978, last four 1563", {"1563"}),
        ("my number is 98765 43210", {"8765", "3210"}),  # a full number: its last four
        # A date or an amount is not a last four.
        ("My date of birth is 20 December 1978.", set()),
        ("December 20, 1978", set()),
        ("twentieth of December nineteen seventy eight", set()),
        ("20 12 1978", set()),
        ("Your next EMI is ₹2,833.33, due on 28 December 2026.", set()),
        ("The total is 4,50,672 rupees and 12 paise.", set()),
        ("I am ready to provide the requested verification details now.", set()),
    ],
)
def test_spoken_last4s_finds_only_what_was_said(said, last4s):
    assert spoken_last4s(said) == last4s


@pytest.mark.parametrize(
    "said, dates",
    [
        ("The last four are 4394 and my date of birth is 20 December 1978", {(1978, 12, 20)}),
        ("4394 20 December 1978", {(1978, 12, 20)}),
        ("My last four are 8980 and my date of birth is twenty eighth May 1987.", {(1987, 5, 28)}),
        ("1563, born the 13th of November 1955", {(1955, 11, 13)}),
        ("born 20/12/1978, last four 1563", {(1978, 12, 20)}),
        ("I am ready to provide the requested verification details now.", set()),
        ("char teen nau char", set()),
    ],
)
def test_spoken_dates_finds_a_date_inside_a_sentence(said, dates):
    assert spoken_dates(said, today=TODAY) == {dt.date(*d) for d in dates}
