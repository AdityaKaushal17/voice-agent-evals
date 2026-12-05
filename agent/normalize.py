"""Turn what callers say into clean values, and amounts into exact strings and speech.

Pure functions, no I/O:

- parse_dob / normalize_last4: verification input as people say it
  ("12 March 1990", "12/03/1990", "twelfth of March nineteen ninety", "double five six seven").
- format_inr / format_date: the exact strings tools hand the LLM
  ("₹1,23,456.78", "28 December 2026").
- speak_amounts: a TTS text transform that voices "₹2,833.33" as
  "2 thousand 833 rupees and 33 paise". Only the audio changes; the transcript and the
  eval events keep the exact string the tool returned.

Dates are read day-first (Indian convention): "03/12/1990" is 3 December 1990.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import AsyncIterable, AsyncIterator
from decimal import ROUND_HALF_UP, Decimal

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip
_MONTHS = {name.lower(): i for i, name in enumerate(MONTH_NAMES, 1)}
_MONTHS |= {name[:3].lower(): i for i, name in enumerate(MONTH_NAMES, 1)} | {"sept": 9}

_UNITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}  # fmt: skip
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}  # fmt: skip
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}  # fmt: skip
_NUMBER_WORDS = set(_UNITS) | set(_TEENS) | set(_TENS) | set(_ORDINALS) | {"thousand", "and"}
_DOB_WORDS = _NUMBER_WORDS | set(_MONTHS)

# Digits as callers say them, in English and in Hindi (Latin script).
_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "shoonya": "0", "ek": "1", "do": "2", "teen": "3", "char": "4",
    "chaar": "4", "paanch": "5", "panch": "5", "chhe": "6", "chhah": "6", "che": "6",
    "saat": "7", "aath": "8", "nau": "9",
}  # fmt: skip
_REPEAT = {"double": 2, "triple": 3}

CENT = Decimal("0.01")


# --------------------------------------------------------------------------- DOB


def parse_dob(text: str, *, today: dt.date | None = None) -> dt.date | None:
    """Parse a spoken or typed date of birth. Returns None if it isn't a plausible past date."""
    today = today or dt.date.today()
    s = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", str(text).lower().strip())

    if m := re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", s):  # 1990-03-12
        return _valid(int(m[1]), int(m[2]), int(m[3]), today)
    if m := re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})\b", s):  # 12/03/1990
        return _valid(_year(m[3], today), int(m[2]), int(m[1]), today)
    if m := re.fullmatch(r"\D*(\d{8})\D*", s):  # 12031990 or 19900312
        d8 = m[1]
        iso = (
            _valid(int(d8[:4]), int(d8[4:6]), int(d8[6:]), today)
            if d8[:2] in ("19", "20")
            else None
        )
        return iso or _valid(int(d8[4:]), int(d8[2:4]), int(d8[:2]), today)

    words = re.findall(r"[a-z]+|\d+", s.replace("-", " "))
    tokens = _words_to_numbers([t for t in words if t.isdigit() or t in _DOB_WORDS])
    months = [i for i, t in enumerate(tokens) if t in _MONTHS]
    if len(months) == 1:
        i = months[0]
        before = [t for t in tokens[:i] if t.isdigit()]
        after = [t for t in tokens[i + 1 :] if t.isdigit()]
        if len(before) == 1 and len(after) == 1:  # 12 March 1990
            day, year = before[0], after[0]
        elif not before and len(after) == 2:  # March 12 1990
            day, year = after
        else:
            return None
        return _valid(_year(year, today), _MONTHS[tokens[i]], int(day), today)
    digits = [t for t in tokens if t.isdigit()]
    if not months and len(digits) == 3:  # "12 3 1990"
        return _valid(_year(digits[2], today), int(digits[1]), int(digits[0]), today)
    return None


def _year(s: str, today: dt.date) -> int:
    if len(s) == 4:
        return int(s)
    if len(s) == 2:  # "90" -> 1990, "03" -> 2003
        yy = int(s)
        return 2000 + yy if 2000 + yy <= today.year else 1900 + yy
    return -1


def _valid(y: int, m: int, d: int, today: dt.date) -> dt.date | None:
    try:
        date = dt.date(y, m, d)
    except ValueError:
        return None
    return date if dt.date(1900, 1, 1) <= date <= today else None


def _words_to_numbers(tokens: list[str]) -> list[str]:
    """'twenty first' -> '21', 'nineteen ninety' -> '1990', 'two thousand and three' -> '2003'."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        value, used = _read_number(tokens, i)
        if used:
            out.append(str(value))
            i += used
        else:
            out.append(tokens[i])
            i += 1
    return out


def _small(tokens: list[str], i: int) -> tuple[int | None, int, bool]:
    """A number from 0 to 99 at tokens[i]: (value, tokens used, is_ordinal)."""
    t = tokens[i] if i < len(tokens) else ""
    nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
    if t in _TENS:
        if nxt in _UNITS and nxt not in ("zero", "oh"):
            return _TENS[t] + _UNITS[nxt], 2, False
        if nxt in _ORDINALS and _ORDINALS[nxt] < 10:
            return _TENS[t] + _ORDINALS[nxt], 2, True
        return _TENS[t], 1, False
    if t in _ORDINALS:
        return _ORDINALS[t], 1, True
    if t in _TEENS:
        return _TEENS[t], 1, False
    if t in _UNITS and t != "oh":
        return _UNITS[t], 1, False
    return None, 0, False


def _read_number(tokens: list[str], i: int) -> tuple[int, int]:
    t, n = tokens[i], len(tokens)
    if t in _UNITS and i + 1 < n and tokens[i + 1] == "thousand":  # two thousand [and] three
        j = i + 2 + (i + 2 < n and tokens[i + 2] == "and")
        rest, used, ordinal = _small(tokens, j)
        if rest is not None and not ordinal:
            return _UNITS[t] * 1000 + rest, j + used - i
        return _UNITS[t] * 1000, 2
    if t in ("nineteen", "twenty") and i + 1 < n:  # nineteen ninety [one], twenty ten
        century = 19 if t == "nineteen" else 20
        if tokens[i + 1] == "oh" and i + 2 < n and tokens[i + 2] in _UNITS:  # nineteen oh five
            return century * 100 + _UNITS[tokens[i + 2]], 3
        if tokens[i + 1] in _TENS or tokens[i + 1] in _TEENS:
            rest, used, ordinal = _small(tokens, i + 1)
            if rest is not None and not ordinal:
                return century * 100 + rest, 1 + used
    value, used, _ = _small(tokens, i)
    return (value, used) if value is not None else (0, 0)


# ------------------------------------------------------------------ phone last-4


def normalize_last4(text: str) -> str | None:
    """Digits of a spoken phone number -> its last four ("4 5 6 7", "double five six seven").

    More than four digits (say, the full number) keeps the last four. Fewer than four -> None.
    """
    s = re.sub(r"\blast (?:four|4)\b|\b(?:four|4) digits\b", " ", str(text).lower())
    # If any digits were said, number words are probably filler ("my last four are 4567").
    has_digits = re.search(r"\d", s) is not None
    tokens = re.findall(r"\d|double|triple" if has_digits else r"[a-z]+", s)
    digits: list[str] = []
    repeat = 1
    for tok in tokens:
        if tok in _REPEAT:
            repeat = _REPEAT[tok]
            continue
        digit = tok if tok.isdigit() else _DIGIT_WORDS.get(tok)
        if digit is not None:
            digits.append(digit * repeat)
            repeat = 1
    joined = "".join(digits)
    return joined[-4:] if len(joined) >= 4 else None


# ------------------------------------------------- what the caller actually said

# Numbers that aren't a phone's last four: amounts ("₹2,833.33", "4,50,672 rupees") and
# numeric dates ("20/12/1978", "1978-12-20").
_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*\d[\d,]*(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:rupees?|rupaye|rupay|paise|paisa)\b"
)
_NUMERIC_DATE = re.compile(
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})\b"
)


def spoken_last4s(text: str) -> set[str]:
    """Every phone last-four the text says: "4394", "43 94", "four three nine four",
    "double five six seven", "char teen nau char", or the end of a full number.

    Numbers that belong to a date ("20 December 1978", "20/12/1978") or an amount don't count,
    so a caller who gave only a date of birth has said no last four.
    """
    s = _AMOUNT.sub(" | ", str(text).lower())
    s = _NUMERIC_DATE.sub(" | ", s)
    s = re.sub(r"\blast (?:four|4)\b|\b(?:four|4) digits\b", " | ", s)
    s = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    tokens = _words_to_numbers(re.findall(r"\d+|[a-z]+|\|", s.replace("-", " ")))
    tokens = [t for t in tokens if t not in ("of", "the")]

    # A spoken date's own numbers: the day before the month ("20 December"), and the day
    # and/or year after it ("December 20, 1978", "December 1978").
    in_date: set[int] = set()
    for i, tok in enumerate(tokens):
        if tok in _MONTHS:
            if i > 0 and tokens[i - 1].isdigit() and len(tokens[i - 1]) <= 2:
                in_date.add(i - 1)
            after = [j for j in (i + 1, i + 2) if j < len(tokens) and tokens[j].isdigit()]
            if after and (j := after[0]) == i + 1:
                in_date.add(j)
                if len(tokens[j]) <= 2 and j + 1 in after:
                    in_date.add(j + 1)

    groups: list[list[str]] = []  # runs of spoken digits
    digits: list[str] = []
    repeat = 1
    for i, tok in enumerate([*tokens, "|"]):
        if tok in _REPEAT:
            repeat = _REPEAT[tok]
            continue
        digit = None if i in in_date else tok if tok.isdigit() else _DIGIT_WORDS.get(tok)
        if digit is not None:
            digits.append(digit * repeat)
        elif digits:
            groups.append(digits)
            digits = []
        repeat = 1

    found: set[str] = set()
    for group in groups:
        if len(group) == 3 and parse_dob(" ".join(group)):
            continue  # "20 12 1978"
        for i in range(len(group)):
            if len(group[i]) > 4:
                found.add(group[i][-4:])  # a full number: its last four
            joined = ""
            for part in group[i:]:
                joined += part
                if len(joined) >= 4:
                    break
            if len(joined) == 4:
                found.add(joined)
    return found


def spoken_dates(text: str, *, today: dt.date | None = None) -> set[dt.date]:
    """Every plausible date of birth the text says, even inside a sentence
    ("the last four are 4394 and my date of birth is 20 December 1978")."""
    today = today or dt.date.today()
    s = str(text).lower()
    found: set[dt.date] = set()
    for piece in [s, *re.split(r"[,;!?]|\.(?!\d)|\band\b", s)]:
        if date := parse_dob(piece, today=today):
            found.add(date)
    # A date run together with other numbers ("4394 20 December 1978"): read around the month.
    words = re.findall(r"[a-z]+|\d+", re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", s))
    tokens = _words_to_numbers([w for w in words if w.isdigit() or w in _DOB_WORDS])
    for i, tok in enumerate(tokens):
        if tok in _MONTHS:
            for window in (tokens[max(i - 1, 0) : i + 2], tokens[i : i + 3]):
                if date := parse_dob(" ".join(window), today=today):
                    found.add(date)
    return found


# --------------------------------------------------------------- amounts, dates


def format_inr(amount: Decimal | int | float | str) -> str:
    """Exact rupee string with Indian digit grouping: 123456.78 -> '₹1,23,456.78'."""
    q = Decimal(str(amount)).quantize(CENT, ROUND_HALF_UP)
    sign = "-" if q < 0 else ""
    whole, frac = f"{abs(q):.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return f"{sign}₹{','.join([*groups, tail])}.{frac}"


def format_date(d: dt.date) -> str:
    """28 December 2026 (locale-independent)."""
    return f"{d.day} {MONTH_NAMES[d.month - 1]} {d.year}"


def amount_to_speech(rupees: int, paise: int) -> str:
    """2833, 33 -> '2 thousand 833 rupees and 33 paise' (lakh/crore, as Indian callers say it)."""
    parts: list[str] = []
    crore, rest = divmod(rupees, 10**7)
    lakh, rest = divmod(rest, 10**5)
    thousand, rest = divmod(rest, 1000)
    for count, unit in ((crore, "crore"), (lakh, "lakh"), (thousand, "thousand")):
        if count:
            parts.append(f"{count} {unit}")
    if rest:
        parts.append(str(rest))
    spoken: list[str] = []
    if parts:
        spoken.append(" ".join(parts) + (" rupee" if rupees == 1 else " rupees"))
    if paise:
        spoken.append(f"{paise} {'paisa' if paise == 1 else 'paise'}")
    return " and ".join(spoken) or "zero rupees"


_AMOUNT = re.compile(r"(?:₹|\bRs\.?|\bINR)\s?(\d+(?:,\d+)*)(?:\.(\d{1,2}))?")
# A tail that may still grow into an amount in the next streamed chunk.
_PARTIAL_AMOUNT = re.compile(r"(?:₹|\bRs\.?|\bINR)\s?[\d,]*(?:\.\d?)?$|\b(?:Rs?|IN?)$")


def speak_text(text: str) -> str:
    """Rewrite every ₹ / Rs / INR amount in `text` into speakable words."""
    return _AMOUNT.sub(
        lambda m: amount_to_speech(int(m[1].replace(",", "")), int((m[2] or "0").ljust(2, "0"))),
        text,
    )


async def speak_amounts(text: AsyncIterable[str]) -> AsyncIterator[str]:
    """Streaming TTS text transform (AgentSession tts_text_transforms) built on speak_text.

    Holds back only a tail that could still be an unfinished amount ("₹2,8"), so ordinary
    text flows to TTS without delay.
    """
    buffer = ""
    async for chunk in text:
        buffer += chunk
        m = _PARTIAL_AMOUNT.search(buffer)
        cut = m.start() if m else len(buffer)
        if cut:
            yield speak_text(buffer[:cut])
            buffer = buffer[cut:]
    if buffer:
        yield speak_text(buffer)
