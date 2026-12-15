# Build context MUST be the repository root so shared packages/sign-dsl and packs/ are included:
#   docker build -f services/translator-api/Dockerfile -t youtube4all-translator-api .

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PACKS_ROOT=/app/packs \
    API_HOST=0.0.0.0 \
    API_PORT=8787

RUN pip install --no-cache-dir uv

WORKDIR /app

# Copy frozen shared DSL package and service definition first for layer caching
COPY packages/sign-dsl/python /app/packages/sign-dsl/python
COPY services/translator-api/pyproject.toml services/translator-api/uv.lock /app/services/translator-api/
COPY services/translator-api/app /app/services/translator-api/app
COPY packs /app/packs

WORKDIR /app/services/translator-api
RUN uv sync --frozen --no-dev

EXPOSE 8787

CMD ["uv", "run", "--no-dev", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8787"]
