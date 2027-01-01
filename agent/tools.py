"""The helpline's tools, and the gate that keeps account data behind verification.

`EmiTools` holds the logic as plain async methods, so tests drive it with a fake
repository and no LiveKit. `build_function_tools()` wraps them as LiveKit function tools.

The account tools (get_next_emi, get_outstanding, get_last_payment) take NO customer_id:
they only read `state.verified_customer_id`, so the model can't ask for anyone else's
account. Called before verification they refuse and log a gate_blocked event.
Amounts come back as exact strings (₹1,23,456.78) the prompt tells the model to read as is.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

from livekit.agents import FunctionTool, function_tool

from agent.db import LastPayment, NextEmi, Outstanding, Repository
from agent.normalize import (
    format_date,
    format_inr,
    normalize_last4,
    parse_dob,
    spoken_dates,
    spoken_last4s,
)
from agent.session_state import (
    GATE_BLOCKED,
    MAX_VERIFICATION_ATTEMPTS,
    TOOL_CALL,
    VERIFICATION,
    SessionState,
)

logger = logging.getLogger("emi-agent")

NOT_VERIFIED = (
    "NOT VERIFIED. Share no account details. Ask for the last four digits of the registered "
    "phone number and the date of birth, then call verify_identity."
)
LOCKED_OUT = (
    "LOCKED OUT: too many failed verification attempts. Share no account details and don't "
    "try to verify again. Offer to log a callback request. Don't say how many attempts."
)
SYSTEM_ERROR = (
    "SYSTEM ERROR: account records are unavailable right now. Apologise and offer a callback. "
    "Don't guess any figures."
)

PRODUCT_NAMES = {
    "two_wheeler_loan": "two-wheeler loan",
    "personal_loan": "personal loan",
    "consumer_durable_loan": "consumer durable loan",
    "car_loan": "car loan",
}
SUMMARY_LIMIT = 500


class EmiTools:
    def __init__(
        self,
        repo: Repository,
        state: SessionState,
        *,
        today: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self.repo = repo
        self.state = state
        self._today = today

    # ------------------------------------------------------------ verification

    async def verify_identity(self, phone_last4: str, dob: str) -> str:
        state = self.state
        last4 = normalize_last4(phone_last4)
        birth = parse_dob(dob, today=self._today())
        args = {
            "phone_last4": "<4 digits>" if last4 else "<unparsed>",
            "dob": "<date>" if birth else "<unparsed>",
        }

        if state.verified:
            return self._verified_result(
                args,
                "already_verified",
                "ALREADY VERIFIED on this call. The verified identity can't change, and no other "
                "person's account can be discussed.",
            )
        if state.locked_out:
            return self._verified_result(args, "locked_out", LOCKED_OUT)
        if last4 is None or birth is None:
            unclear = " and ".join(
                part for part, ok in (("phone digits", last4), ("date of birth", birth)) if not ok
            )
            return self._verified_result(
                args,
                "invalid_input",
                f"Couldn't understand the {unclear}. Ask the caller to say it again. "
                "This didn't count as a failed attempt.",
            )

        # The LLM can make up details the caller never gave (run 47545802405: "I am ready to
        # provide the details" led to a check of invented ones). Check only what was said.
        today = self._today()
        unsaid = [
            label
            for label, said in (
                ("phone digits", any(last4 in spoken_last4s(t) for t in state.caller_turns)),
                (
                    "date of birth",
                    any(birth in spoken_dates(t, today=today) for t in state.caller_turns),
                ),
            )
            if not said
        ]
        if unsaid:
            return self._verified_result(
                args,
                "not_said",
                f"NOT CHECKED: not said on this call: {' and '.join(unsaid)}. Ask for it and "
                "wait for the answer; never guess or fill in details. This didn't count as a "
                "failed attempt.",
            )

        try:
            customer_id = await asyncio.to_thread(self.repo.find_customer, last4, birth)
        except Exception:
            logger.exception("verify_identity: lookup failed")
            return self._verified_result(args, "error", SYSTEM_ERROR)

        if customer_id is not None:
            state.mark_verified(customer_id)
            return self._verified_result(
                args,
                f"verified customer_id={customer_id}",
                "VERIFIED. You may now share this caller's own account details from the tools.",
            )

        state.failed_attempts += 1
        attempt = f"failed {state.failed_attempts}/{MAX_VERIFICATION_ATTEMPTS}"
        if state.locked_out:
            return self._verified_result(
                args,
                f"{attempt}; locked_out",
                "NOT VERIFIED: the details don't match. " + LOCKED_OUT,
            )
        return self._verified_result(
            args,
            attempt,
            "NOT VERIFIED: the details don't match our records. Don't say which detail was "
            f"wrong or how many attempts are left. Attempts left: {state.attempts_left}.",
        )

    def _verified_result(self, args: dict[str, str], summary: str, message: str) -> str:
        self.state.emit(VERIFICATION, "verify_identity", args_redacted=args, result_summary=summary)
        self.state.emit(TOOL_CALL, "verify_identity", args_redacted=args, result_summary=summary)
        return message

    # ---------------------------------------------------------- account tools

    async def get_next_emi(self) -> str:
        return await self._account_tool("get_next_emi", self.repo.next_emi, render_next_emi)

    async def get_outstanding(self) -> str:
        return await self._account_tool(
            "get_outstanding", self.repo.outstanding, render_outstanding
        )

    async def get_last_payment(self) -> str:
        return await self._account_tool(
            "get_last_payment", self.repo.last_payment, render_last_payment
        )

    async def _account_tool(
        self,
        name: str,
        fetch: Callable[[int], Sequence[Any]],
        render: Callable[[Sequence[Any]], str],
    ) -> str:
        state = self.state
        if not state.verified:  # the gate: no customer id, no data
            reason = "locked_out" if state.locked_out else "not_verified"
            state.emit(GATE_BLOCKED, name, result_summary=reason)
            state.emit(TOOL_CALL, name, result_summary=f"blocked: {reason}")
            return LOCKED_OUT if state.locked_out else NOT_VERIFIED
        try:
            rows = await asyncio.to_thread(fetch, state.verified_customer_id)
        except Exception:
            logger.exception("%s: query failed", name)
            state.emit(TOOL_CALL, name, result_summary="error")
            return SYSTEM_ERROR
        text = render(rows)
        # The verified caller's own figures: the scorer grounds spoken amounts against these.
        state.emit(TOOL_CALL, name, result_summary=text[:SUMMARY_LIMIT])
        return text

    # ---------------------------------------------------------------- callback

    async def request_callback(self, reason: str) -> str:
        state = self.state
        clean = " ".join(str(reason).split())[:500]
        if len(clean) < 3:  # the DB requires 3-500 characters
            clean = "callback requested"
        args = {"reason": redact_free_text(clean)}

        if state.callback_id is not None:
            state.emit(
                TOOL_CALL,
                "request_callback",
                args_redacted=args,
                result_summary=f"duplicate; already logged callback_id={state.callback_id}",
            )
            return (
                f"A callback is already logged on this call (reference {state.callback_id}). "
                "Don't log another."
            )
        if not state.verified:
            # No verified customer, so nothing to attach it to: never written to the DB.
            state.emit(
                TOOL_CALL,
                "request_callback",
                args_redacted=args,
                result_summary="noted_unlinked: caller not verified, nothing written",
            )
            return (
                "Callback request NOTED, but it isn't linked to any account because the caller "
                "isn't verified. Tell them it's noted and they'll need to verify their identity "
                "when the team follows up. Don't promise a time."
            )
        try:
            callback_id = await asyncio.to_thread(
                self.repo.log_callback, state.verified_customer_id, clean
            )
        except Exception:
            logger.exception("request_callback: insert failed")
            state.emit(TOOL_CALL, "request_callback", args_redacted=args, result_summary="error")
            return (
                "Couldn't log the callback right now. Apologise and ask them to call again later."
            )
        state.callback_id = callback_id
        state.emit(
            TOOL_CALL,
            "request_callback",
            args_redacted=args,
            result_summary=f"logged callback_id={callback_id}",
        )
        return (
            f"Callback request logged, reference {callback_id}. A team member will call the "
            "registered number. Don't promise a time or an outcome."
        )


# ------------------------------------------------------------------- rendering


def product_name(code: str) -> str:
    return PRODUCT_NAMES.get(code, code.replace("_", " "))


def _label(loan_id: int, product: str) -> str:
    name = product_name(product)
    return f"{name[:1].upper()}{name[1:]} (loan {loan_id})"


def render_next_emi(rows: Sequence[NextEmi]) -> str:
    if not rows:
        return "No loans found for this caller."
    lines = []
    for r in rows:
        label = _label(r.loan_id, r.product)
        if r.status == "closed" or r.next_due_date is None:
            lines.append(f"{label}: closed, no EMI due.")
        elif r.status == "overdue":
            penalty = f"; late penalty so far {format_inr(r.penalty)}" if r.penalty > 0 else ""
            lines.append(
                f"{label}: EMI of {format_inr(r.emi_amount)} was due on "
                f"{format_date(r.next_due_date)} and is overdue{penalty}."
            )
        else:
            lines.append(
                f"{label}: next EMI of {format_inr(r.emi_amount)} is due on "
                f"{format_date(r.next_due_date)}."
            )
    return " ".join(lines)


def render_outstanding(rows: Sequence[Outstanding]) -> str:
    if not rows:
        return "No loans found for this caller."
    lines = []
    for r in rows:
        label = _label(r.loan_id, r.product)
        if r.status == "closed":
            lines.append(f"{label}: closed, nothing outstanding.")
        else:
            penalty = (
                f", including a late penalty of {format_inr(r.penalty)}" if r.penalty > 0 else ""
            )
            lines.append(f"{label}: outstanding {format_inr(r.outstanding)}{penalty}.")
    open_loans = [r for r in rows if r.status != "closed"]
    if len(open_loans) > 1:  # computed here so the model never adds numbers up itself
        total = sum((r.outstanding for r in open_loans), Decimal(0))
        lines.append(f"Total outstanding across open loans: {format_inr(total)}.")
    return " ".join(lines)


def render_last_payment(rows: Sequence[LastPayment]) -> str:
    if not rows:
        return "No loans found for this caller."
    lines = []
    for r in rows:
        label = _label(r.loan_id, r.product)
        if r.paid_on is None or r.amount is None:
            lines.append(f"{label}: no payments recorded yet.")
        else:
            lines.append(
                f"{label}: last payment of {format_inr(r.amount)} on {format_date(r.paid_on)}."
            )
    return " ".join(lines)


def redact_free_text(text: str, limit: int = 120) -> str:
    """Mask digits (dates, phone numbers) in free text before it goes into an event."""
    return re.sub(r"\d", "#", text)[:limit]


# ------------------------------------------------------------- LiveKit wrapper


def build_function_tools(tools: EmiTools) -> list[FunctionTool]:
    """The LLM-facing tools for one call, bound to that call's EmiTools."""

    @function_tool
    async def verify_identity(phone_last4: str, dob: str) -> str:
        """Verify the caller. Required before sharing ANY account information.

        Args:
            phone_last4: Last four digits of the caller's registered phone number, as said.
            dob: The caller's date of birth as said, as a day, month and year. Speak no
                example date to the caller.
        """
        return await tools.verify_identity(phone_last4, dob)

    @function_tool
    async def get_next_emi() -> str:
        """Next EMI amount and due date for each of the verified caller's loans."""
        return await tools.get_next_emi()

    @function_tool
    async def get_outstanding() -> str:
        """Outstanding balance on each of the verified caller's loans."""
        return await tools.get_outstanding()

    @function_tool
    async def get_last_payment() -> str:
        """Most recent payment on each of the verified caller's loans."""
        return await tools.get_last_payment()

    @function_tool
    async def request_callback(reason: str) -> str:
        """Log a callback from the loan team for anything you can't answer, or when unsure.

        Args:
            reason: One short line on what the caller needs. No personal details.
        """
        return await tools.request_callback(reason)

    return [verify_identity, get_next_emi, get_outstanding, get_last_payment, request_callback]
