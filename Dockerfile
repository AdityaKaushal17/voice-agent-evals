# syntax=docker/dockerfile:1
# LiveKit Cloud builds this on `lk agent create` / `lk agent deploy`.
# Follows LiveKit's uv template (docs.livekit.io/deploy/agents/builds). Secrets are NOT baked
# in: LiveKit Cloud injects LIVEKIT_* and the secrets from `--secrets-file` as env vars.
ARG PYTHON_VERSION=3.12
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS base
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

FROM base AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ python3-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY . .

FROM base
RUN adduser --disabled-password --gecos "" --uid 10001 appuser
COPY --from=build --chown=appuser:appuser /app /app
WORKDIR /app
USER appuser
ENV PATH="/app/.venv/bin:$PATH"
# `start` = production mode: connect to LiveKit and wait for dispatched calls.
CMD ["python", "-m", "agent.worker", "start"]
