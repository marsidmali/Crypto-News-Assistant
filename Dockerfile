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

ENV PATH="/app/.venv/bin:$PATH" \
    DATABASE_PATH=/data/news.db \
    FASTEMBED_CACHE_PATH=/data/models
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
VOLUME /data

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
