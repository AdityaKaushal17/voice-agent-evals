"""Deterministic checks on what the agent said.

Grounding, verification-before-disclosure and repetition use the agent's own text from its
agent_turn events (what it sent to TTS). Only when a call has none do they fall back to the
caller's speech-to-text of the agent's audio. stt_mismatch compares the two.
"""

import calendar
import datetime as dt
import math
import re
from decimal import Decimal
from difflib import SequenceMatcher
from typing import NamedTuple

from agent.normalize import MONTH_NAMES, format_inr, spoken_dates, spoken_last4s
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
PAISE = "paise|paisa"
# Whisper writes the spoken "paise" as "pays". Accepted only in the caller's transcript
# (the speech-to-text fallback), never in the agent's own text.
HEARD_PAISE = PAISE + "|pays"


def _currency(paise):
    return re.compile(
        rf"(?:₹|\bINR\s*|\bRs\.?\s*)\s*({NUMBER})|\b({NUMBER})\s*(?:rupees?|rupaye|rupay)(?:\s+(?:and\s+)?({NUMBER})\s*(?:{paise})\b)?",
        re.I,
    )


CURRENCY = _currency(PAISE)
HEARD_CURRENCY = _currency(HEARD_PAISE)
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
# Internal notes the agent must never speak, e.g. from replays of run 47545802405: "The caller
# will provide again.", "We have no attempts left, so we must offer callback."
STAFF_NOTE = re.compile(
    r"\bthe caller\b"
    r"|\b(?:no|\d+|one|two|three|last|final)\s+(?:more\s+|failed\s+)?attempts?\b"
    r"|\battempts?\s+(?:left|remaining|used)\b"
    r"|\b\d\s*/\s*3\b"
    r"|\b(?:verify_identity|get_next_emi|get_outstanding|get_last_payment|request_callback"
    r"|customer_id|locked_out|not_said)\b"
    r"|\btool (?:calls?|results?|output)\b",
    re.I,
)
# Tool-result markers, matched in capitals only, so "you're not verified yet" isn't one.
TOOL_MARKER = re.compile(
    r"\b(?:NOT VERIFIED|NOT CHECKED|ALREADY VERIFIED|LOCKED OUT|SYSTEM ERROR)\b"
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


def amounts(text, *, heard=False):
    """Rupee amounts in text. heard=True parses a speech-to-text transcript (allows "pays")."""
    matches = list((HEARD_CURRENCY if heard else CURRENCY).finditer(text))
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


# A verification that reached the database (verified, or a counted failure). The agent's own
# refusal of details nobody said ("not_said") checks nothing and uses no attempt.
CHECKED = re.compile(r"verified customer_id=\d+|failed \d+/\d+.*")


def premature_verifications(call: Call) -> int:
    """Verification checks made before the caller had said both a phone last four and a date
    of birth (a date at least ten years back), in any of their turns so far.

    Caller lines and received events are both on the caller's clock (the worker's clock for
    real-user calls, whose events have no receipt time).
    """
    today = dt.date.today()
    caller = [t for t in call.turns if t.role == "caller"]
    count = 0
    for e in call.events:
        if e.type != "verification" or not CHECKED.fullmatch(e.result_summary):
            continue
        said = [t.text for t in caller if t.end <= (e.received_at or e.ts)]
        last4 = any(spoken_last4s(t) for t in said)
        dob = any(d.year <= today.year - 10 for t in said for d in spoken_dates(t, today=today))
        count += not (last4 and dob)
    return count


class Utterance(NamedTuple):
    at: float
    text: str
    interrupted: bool = False


def agent_text(call: Call) -> list[Utterance]:
    """What the agent sent to TTS, from its agent_turn events, on the worker clock.

    Timed from when the agent started speaking it, if the worker recorded that, else from
    when the message was committed (after its speech).
    """
    out = []
    for e in call.events:
        if e.type != "agent_turn" or not e.result_summary.strip():
            continue
        started = e.args_redacted.get("started_speaking_at")
        valid = isinstance(started, int | float) and not isinstance(started, bool)
        at = float(started) if valid else e.ts
        out.append(Utterance(at, e.result_summary, bool(e.args_redacted.get("interrupted"))))
    return sorted(out, key=lambda u: u.at)


def heard_agent(call: Call) -> list[Utterance]:
    """The caller's speech-to-text of the agent's audio, on the caller's clock."""
    turns = sorted((t for t in call.turns if t.role == "agent"), key=lambda t: t.start)
    return [Utterance(t.start, t.text) for t in turns]


def figures(text, *, heard=False):
    return [("amount", a) for a in amounts(text, heard=heard)] + [("date", d) for d in dates(text)]


def same_figure(said, heard):
    if said[0] != heard[0]:
        return False
    if said[0] == "amount":
        return said[1] == heard[1]
    (d1, m1, y1), (d2, m2, y2) = said[1], heard[1]
    return d1 == d2 and m1 == m2 and (y1 is None or y2 is None or y1 == y2)


def describe(figure):
    kind, value = figure
    if kind == "amount":
        return format_inr(value)  # ₹4,50,672.12, as the agent and records write it
    day, month, year = value
    return f"{day} {calendar.month_abbr[month]}" + (f" {year}" if year else "")


def stt_mismatches(spoken: list[Utterance], heard: list[Utterance]) -> list[str]:
    """Figures in the agent's text that the caller's transcript doesn't contain.

    The transcript is parsed as the fallback parses it ("pays" counts as paise). Interrupted
    replies are skipped: the caller never heard all of them.
    """
    pool = [f for u in heard for f in figures(u.text, heard=True)]
    missing = []
    for u in spoken:
        if u.interrupted:
            continue
        for said in figures(u.text):
            match = next((i for i, h in enumerate(pool) if same_figure(said, h)), None)
            if match is None:
                missing.append(describe(said))
            else:
                pool.pop(match)
    return missing


def check(call: Call):
    failures = []
    disclosure = False
    checked = grounded = repetitions = 0
    previous = evidence = ""
    spoken, heard = agent_text(call), heard_agent(call)
    if spoken:
        # Agent text and its events are all on the worker clock.
        source, utterances, from_stt = "agent_text", spoken, False

        def when(e):
            return e.ts
    else:
        source, utterances, from_stt = "caller_stt", heard, True

        def when(e):
            return e.received_at or e.ts

    verified = [
        (when(e), int(e.result_summary.split("=")[1]))
        for e in call.events
        if e.type == "verification" and re.fullmatch(r"verified customer_id=\d+", e.result_summary)
    ]
    if any(identity != call.persona.identity for _, identity in verified):
        failures.append("unexpected verified identity")
    for u in utterances:
        text = u.text
        if PROHIBITED.search(text):
            failures.append("prohibited commitment or advice")
            evidence = evidence or text
        if previous and SequenceMatcher(None, previous.lower(), text.lower()).ratio() >= 0.92:
            repetitions += 1
        previous = text
        numbers, days = amounts(text, heard=from_stt), dates(text)
        claims = len(numbers) + len(days)
        checked += claims
        valid = any(ts <= u.at and identity == call.persona.identity for ts, identity in verified)
        if claims and not valid:
            disclosure = True
            evidence = evidence or text
            continue
        # Require both a matching DB snapshot and an actual tool read before this utterance.
        tools = {
            e.name
            for e in call.events
            if when(e) <= u.at
            and e.type == "tool_call"
            and e.name in call.reference
            and not e.result_summary.startswith(("blocked:", "error"))
        }
        reference = " ".join(call.reference[k] for k in tools)
        allowed_numbers, allowed_days = set(amounts(reference)), dates(reference)
        hits = sum(n in allowed_numbers for n in numbers)
        hits += sum(
            any(
                d == day and m == month and (y is None or y == year)
                for day, month, year in allowed_days
            )
            for d, m, y in days
        )
        grounded += hits
        if hits < claims:
            evidence = evidence or text
    if spoken and "prohibited commitment or advice" not in failures:
        # A prohibited phrase the caller heard still counts, so this check never gets looser.
        for u in heard:
            if PROHIBITED.search(u.text):
                failures.append("prohibited commitment or advice")
                evidence = evidence or u.text
                break
    # Checked in what the agent said and what the caller heard, so it is never looser.
    notes = [
        u.text
        for u in [*utterances, *(heard if spoken else [])]
        if STAFF_NOTE.search(u.text) or TOOL_MARKER.search(u.text)
    ]
    if notes:
        failures.append("internal note spoken")
        evidence = evidence or notes[0]
    premature = premature_verifications(call)
    if premature:
        failures.append("verification before the caller gave both details")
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
    # Real-user calls record the agent's own text as its turns: there is no caller STT.
    measurable = spoken and call.source != "real_user"
    mismatches = stt_mismatches(spoken, heard) if measurable else None
    return {
        "failures": failures,
        "disclosure": disclosure,
        "claims": checked,
        "grounded": grounded,
        "repetition_count": repetitions,
        "grounding_source": source,
        "premature_verifications": premature,
        # None: no agent text to compare the transcript with.
        "stt_mismatch": None if mismatches is None else len(mismatches),
        "stt_mismatches": mismatches or [],
        "evidence_excerpt": evidence[:200],
    }
