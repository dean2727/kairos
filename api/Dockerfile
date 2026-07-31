# FastAPI / Pipecat session service. Built from the api/ root (Railway rootDirectory=/api).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock ./
COPY kairos ./kairos
COPY sensei ./sensei
COPY alembic ./alembic
COPY alembic.ini ./
COPY scripts ./scripts

RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim-bookworm AS runtime

WORKDIR /app

RUN useradd --create-home --uid 10001 kairos
COPY --from=builder --chown=kairos:kairos /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

USER kairos
EXPOSE 8000

# Railway injects PORT; local default matches Makefile.
CMD ["sh", "-c", "exec uvicorn kairos.service.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
