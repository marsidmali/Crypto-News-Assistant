FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

WORKDIR /app

# Dependencies change rarely, so they get their own layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md streamlit_app.py ./
COPY .streamlit .streamlit
COPY crypto_news crypto_news
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/app/models
RUN useradd --create-home app && mkdir models && chown app models
USER app
# Part of the image, so that a new container can search at once.
RUN python -c "from crypto_news.search import LocalEmbedder; LocalEmbedder().embed(['ready'])"

EXPOSE 8000
# The API. compose.yaml runs the web app and the collector from this image too.
CMD ["sh", "-c", "exec uvicorn crypto_news.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
