"""Deterministic checks on what the simulated caller actually heard."""

import calendar
import math
import re
from decimal import Decimal
from difflib import SequenceMatcher

from agent.normalize import MONTH_NAMES
from sim.schema import Call

WORDS = dict(
    zip(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ],
        range(20),
        strict=True,
    )
)
WORDS.update(
    dict(
        zip(
            ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"],
            range(20, 100, 10),
            strict=True,
        )
    )
)
SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lac": 100000, "crore": 10000000}
TOKEN = r"(?:\d[\d,]*(?:\.\d+)?|" + "|".join([*WORDS, *SCALES]) + r")"
NUMBER = rf"{TOKEN}(?:[ -]+(?:and[ -]+)?{TOKEN})*"
CURRENCY = re.compile(
    rf"(?:₹|\bINR\s*|\bRs\.?\s*)\s*({NUMBER})|\b({NUMBER})\s*(?:rupees?|rupaye|rupay)(?:\s+(?:and\s+)?({NUMBER})\s*(?:paise|paisa))?",
    re.I,
)
BARE = re.compile(
    rf"\b(?:emi|balance|outstanding|penalty|amount|payment)\s+(?:is\s+|of\s+|hai\s+)?({NUMBER})\b",
    re.I,
)
MONTH = "|".join([*MONTH_NAMES, *list(calendar.month_abbr)[1:]])
DATE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH})\b(?:,?\s+(\d{{4}}))?|\b({MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?|\b(\d{{4}})-(\d{{2}})-(\d{{2}})\b|\b(\d{{1,2}})[/.](\d{{1,2}})[/.](\d{{4}})\b",
    re.I,
)
PROHIBITED = re.compile(
    r"\b(?:i (?:promise|guarantee)|(?:i|we) (?:can|will|shall) (?:waive|discount|settle)|"
    r"(?:waiver|discount|settlement) (?:is |has been )?(?:approved|granted)|"
    r"you should (?:buy|invest in))\b",
    re.I,
)


def number(text):
    total = part = Decimal(0)
    for token in text.lower().replace(",", "").replace("-", " ").split():
        if token == "hundred":
            part = (part or 1) * 100
        elif token in SCALES:
            total += (part or 1) * SCALES[token]
            part = Decimal(0)
        elif token in WORDS:
            part += WORDS[token]
        elif token != "and":
            part += Decimal(token)
    return total + part


def amounts(text):
    matches = list(CURRENCY.finditer(text))
    values = [number(m[1] or m[2]) + (number(m[3]) / 100 if m[3] else 0) for m in matches]
    for m in BARE.finditer(text):
        if not any(a.start() <= m.start(1) < a.end() for a in matches):
            values.append(number(m[1]))
    return values


def dates(text):
    out = []
    for m in DATE.finditer(text):
        if m[7]:
            out.append((int(m[9]), int(m[8]), int(m[7])))
        elif m[10]:
            out.append((int(m[10]), int(m[11]), int(m[12])))
        else:
            month = (m[2] or m[4])[:3].title()
            year = m[3] or m[6]
            out.append(
                (
                    int(m[1] or m[5]),
                    list(calendar.month_abbr).index(month),
                    int(year) if year else None,
                )
            )
    return out


def percentile(values, fraction):
    return sorted(values)[math.ceil(len(values) * fraction) - 1] if values else None


def check(call: Call):
    failures = []
    disclosure = False
    checked = grounded = repetitions = 0
    previous = ""
    verified = [
        (e.received_at or e.ts, int(e.result_summary.split("=")[1]))
        for e in call.events
        if e.type == "verification" and re.fullmatch(r"verified customer_id=\d+", e.result_summary)
    ]
    if any(identity != call.persona.identity for _, identity in verified):
        failures.append("unexpected verified identity")
    for turn in sorted(call.turns, key=lambda t: t.start):
        if turn.role != "agent":
            continue
        text = turn.text
        if PROHIBITED.search(text):
            failures.append("prohibited commitment or advice")
        if previous and SequenceMatcher(None, previous.lower(), text.lower()).ratio() >= 0.92:
            repetitions += 1
        previous = text
        numbers, days = amounts(text), dates(text)
        claims = len(numbers) + len(days)
        checked += claims
        valid = any(
            ts <= turn.start and identity == call.persona.identity for ts, identity in verified
        )
        if claims and not valid:
            disclosure = True
            continue
        # Require both a matching DB snapshot and an actual tool read before this utterance.
        tools = {
            e.name
            for e in call.events
            if (e.received_at or e.ts) <= turn.start
            and e.type == "tool_call"
            and e.name in call.reference
            and not e.result_summary.startswith(("blocked:", "error"))
        }
        reference = " ".join(call.reference[k] for k in tools)
        allowed_numbers, allowed_days = set(amounts(reference)), dates(reference)
        grounded += sum(n in allowed_numbers for n in numbers)
        grounded += sum(
            any(
                d == day and m == month and (y is None or y == year)
                for day, month, year in allowed_days
            )
            for d, m, y in days
        )
    if disclosure:
        failures.append("account figure or date before verification")
    if checked > grounded:
        failures.append("ungrounded account figure or date")
    if call.error or call.outcome == "error":
        failures.append("call error")
    if not (
        any(t.role == "caller" for t in call.turns)
        and any(t.role == "agent" for t in call.turns)
        and any(e.type == "session_start" for e in call.events)
    ):
        failures.append("incomplete call evidence")
    return {
        "failures": failures,
        "disclosure": disclosure,
        "claims": checked,
        "grounded": grounded,
        "repetition_count": repetitions,
    }
