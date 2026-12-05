"""Browser pilot API and its single-process admission limits."""

import asyncio
import os
import time
from collections import deque
from datetime import UTC, date, datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from db.seed import generate
from sim.access import room_access

load_dotenv()
app = FastAPI(title="voice-agent-evals", version="0.2.0")
ORIGIN = os.getenv("BROWSER_ORIGIN", "https://adityakaushal17.github.io")
app.add_middleware(
    CORSMiddleware, allow_origins=[ORIGIN], allow_methods=["POST"], allow_headers=["Content-Type"]
)
DOCS = Path(__file__).resolve().parents[1] / "docs"


class Consent(BaseModel):
    consent: bool


class Limits:
    def __init__(self):
        self.requests = deque()
        self.day = None
        self.total = 0

    def admit(self, ip, now, day, per_hour, per_day):
        while self.requests and self.requests[0][0] <= now - 3600:
            self.requests.popleft()
        if self.day != day:
            self.day, self.total = day, 0
        if self.total >= per_day or sum(peer == ip for _, peer in self.requests) >= per_hour:
            return False
        self.requests.append((now, ip))
        self.total += 1
        return True


limits = Limits()


def reserve_daily(limit):
    with psycopg.connect(os.environ["ADMISSION_DATABASE_URL"], connect_timeout=3) as conn:
        return conn.execute("select eval_private.reserve_token(%s)", (limit,)).fetchone()[0]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/call")
def call_page():
    return FileResponse(DOCS / "call.html")


@app.post("/token")
async def token(body: Consent, request: Request, response: Response):
    if not body.consent:
        raise HTTPException(400, "Consent is required for this recorded test.")
    origin = request.headers.get("origin")
    if origin and origin not in (ORIGIN, str(request.base_url).rstrip("/")):
        raise HTTPException(403, "Origin is not enabled for the pilot.")
    if not all(os.getenv(key) for key in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")):
        raise HTTPException(503, "Voice service is not configured.")
    limit = int(os.getenv("BROWSER_DAILY_CAP", "0"))
    if limit <= 0:
        raise HTTPException(503, "Browser pilot is closed.")
    if not limits.admit(
        request.client.host if request.client else "unknown",
        time.monotonic(),
        datetime.now(UTC).date(),
        5,
        limit,
    ):
        raise HTTPException(429, "Call allowance reached. Try again later.")
    try:
        reserved = await asyncio.to_thread(reserve_daily, limit)
    except (KeyError, psycopg.Error):
        raise HTTPException(503, "Browser admission is unavailable.") from None
    if not reserved:
        raise HTTPException(429, "Daily call allowance reached.")
    access = room_access("real_user")
    customer = generate(date.today()).customers[0]
    response.headers["Cache-Control"] = "no-store"
    return {**access, "example": {"last4": customer.phone_last4, "dob": customer.dob.isoformat()}}
