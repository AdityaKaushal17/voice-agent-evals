"""Small FastAPI service (Render free tier).

Today it only serves /health. Later it can mint LiveKit room tokens for the
browser call link. Founders never get this URL (Render sleeps after 15 min);
they get the GitHub Pages scorecard and the phone number.
"""

from fastapi import FastAPI

app = FastAPI(title="voice-agent-evals", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
