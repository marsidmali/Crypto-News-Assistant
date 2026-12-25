FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md streamlit_app.py ./
COPY .streamlit .streamlit
COPY crypto_news crypto_news
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" FASTEMBED_CACHE_PATH=/app/models
RUN useradd --create-home app && mkdir models && chown app models
USER app
# Bundle the embedding model.
RUN python -c "from crypto_news.search import LocalEmbedder; LocalEmbedder().embed(['ready'])"

# SERVICE is "api" or "web". PORT sets the port.
ENV SERVICE=api
CMD ["sh", "-c", "exec crypto-news serve $SERVICE --host 0.0.0.0"]
