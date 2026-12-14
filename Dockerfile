# One image for every bakers service; compose picks the command per service (SPEC §12).
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# pdftotext: fallback parser for PDFs that fail the recipe template check (SPEC §5).
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so code edits don't bust this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY config ./config
COPY prompts ./prompts
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev

ENTRYPOINT ["bakers"]
CMD ["--help"]
