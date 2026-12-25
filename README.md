# Crypto News Assistant

[![CI](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An AI pipeline that follows crypto news around the clock. It collects articles from ten publishers,
summarises each one, judges its likely market effect, and answers questions with links to its sources.
It runs on open models with [Ollama](https://ollama.com), using **Gemma 4 12B** by default.

## Features

- **News feed**: AI summaries with search and filters by coin, source and sentiment.
- **Sentiment by coin**: which coins get good or bad news in a period.
- **Ask the news**: a chat assistant that searches the articles and cites them.
- **JSON API** with interactive documentation.
- **Scheduled collection** that keeps working when a source is down.

## Architecture

```mermaid
flowchart LR
    feeds[RSS feeds] --> collector[Collector]
    collector <--> ollama[Gemma 4<br>on Ollama]
    collector --> db[(PostgreSQL<br>+ pgvector)]
    db <--> api[FastAPI<br>+ AI agent]
    api <--> llm[Gemma 4]
    api <--> ui[Streamlit]
```

| Component | Technology | Role |
|---|---|---|
| Collector | httpx, feedparser | Reads all feeds concurrently, on a schedule |
| Analysis | Pydantic AI, Ollama | Returns a validated summary, sentiment and list of coins |
| Storage | PostgreSQL, pgvector | Articles, embeddings, conversations and usage limits, with versioned migrations |
| Search | Full-text and vector search | Combines both rankings in one query and favours recent news |
| Assistant | Pydantic AI agent | Searches the news with tools and cites the articles it used |
| API | FastAPI | Serves the news and the assistant |
| Web app | Streamlit | Uses the API only |

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) and about 16 GB of memory. A graphics card makes
the AI much faster.

```bash
git clone https://github.com/marsidmali/Crypto-News-Assistant.git
cd Crypto-News-Assistant
docker compose up --build
```

The first start downloads the model, about 8 GB. Then open:

- the web app at <http://localhost:8501>
- the API documentation at <http://localhost:8000/docs>

## Configuration

Settings are environment variables. Copy [`example.env`](example.env) to `.env` to change them.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `ollama:gemma4:12b` in Docker | The model, as `provider:model` |
| `OLLAMA_BASE_URL` | local Ollama | Address of the Ollama server |
| `DATABASE_URL` | local database | PostgreSQL connection string |
| `API_URL` | `http://localhost:8000` | Where the web app finds the API |
| `API_KEY` | none | If set, questions to the API require it |
| `QUESTIONS_PER_DAY` | `200` | Limit for all users together |
| `RETENTION_DAYS` | `14` | How long articles are kept |

`LLM_MODEL` also accepts hosted models from OpenRouter, OpenAI, Anthropic and Ollama's cloud, with the
matching API key.

## Deployment

The parts can run on separate services:

| Part | Runs on | Setup |
|---|---|---|
| Database | Any PostgreSQL with pgvector, such as [Neon](https://neon.com) | Create a database and copy its connection string |
| Collector | GitHub Actions, every three hours, with Gemma 4 on the same machine | Add the repository secret `DATABASE_URL` |
| API | [Render](https://render.com), from `render.yaml` | Create a Blueprint and enter `DATABASE_URL` and `OPENROUTER_API_KEY` |
| Web app | [Streamlit Community Cloud](https://share.streamlit.io) | Deploy `streamlit_app.py` with the secrets `API_URL` and `API_KEY` |

The hosted API answers questions with Gemma 4 31B through [OpenRouter](https://openrouter.ai), because
web hosts rarely have the memory for a local model.

## Security and content

- Article text is treated as untrusted. The agent has read-only tools, links written by the model are
  removed, and sources come from the database.
- Only short excerpts and generated summaries are stored, never a publisher's full article.
- Daily and per-conversation limits cap the use of the model.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync
uv run pytest                                      # starts its own PostgreSQL
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

To run the parts without Docker, set `DATABASE_URL` in `.env`:

```bash
uv run crypto-news ingest                 # collect once, or repeat with --every MINUTES
uv run uvicorn crypto_news.api:app
uv run streamlit run streamlit_app.py
uv run crypto-news ask "Any ETF news?"
```

| Workflow | Checks |
|---|---|
| CI | Linting, types, tests, and that the containers start |
| Integration | The whole pipeline with real feeds, the real model and a real database |
| Analysis quality | The model must judge at least 10 of 12 labelled articles correctly |

## Disclaimer

Summaries and answers are generated by AI and can be wrong. This is not financial advice.

## License

[MIT](LICENSE)
