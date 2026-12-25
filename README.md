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

With [Docker](https://docs.docker.com/get-docker/) installed:

```bash
git clone https://github.com/marsidmali/Crypto-News-Assistant.git
cd Crypto-News-Assistant
docker compose up --build
```

Open <http://localhost:8501>. The API documentation is at <http://localhost:8000/docs>.

This starts quickly and shows sample articles, without a language model. For real news and the chat
assistant, run the full version. It downloads Gemma 4, about 8 GB, and needs about 16 GB of memory. A
graphics card makes it much faster.

```bash
cp example.env .env
docker compose up --build
```

## Configuration

Settings are environment variables. Copy [`example.env`](example.env) to `.env` to change them.

| Variable | Default | Meaning |
|---|---|---|
| `COMPOSE_PROFILES` | none | `ai` adds Ollama, the model and the collector to Docker Compose |
| `LLM_MODEL` | none | The model as `provider:model`, with optional backups after commas |
| `OLLAMA_BASE_URL` | local Ollama | Address of the Ollama server |
| `DATABASE_URL` | local database | PostgreSQL connection string |
| `API_URL` | `http://localhost:8000` | Where the web app finds the API |
| `API_KEY` | none | If set, questions to the API require it |
| `QUESTIONS_PER_DAY` | `200` | Limit for all users together |
| `RETENTION_DAYS` | `14` | How long articles are kept |

`LLM_MODEL` accepts models from Ollama, OpenRouter, OpenAI and Anthropic. Hosted ones need their API key.

## Deployment

The project depends on no particular cloud. It needs three things, and each can be replaced by changing a
setting:

| Need | Setting | Examples |
|---|---|---|
| A host for two containers | `SERVICE` is `api` or `web`, `PORT` is the port | Railway, Render, Google Cloud Run, AWS, any server with Docker |
| PostgreSQL with pgvector | `DATABASE_URL` | Neon, Supabase, Railway, Amazon RDS, your own |
| A language model | `LLM_MODEL` and its key | Ollama, OpenRouter, OpenAI, Anthropic |

1. Deploy the [`Dockerfile`](Dockerfile) twice, with `SERVICE=api` and `SERVICE=web`.
2. Give the API `DATABASE_URL`, `LLM_MODEL`, the model's key, and an `API_KEY` of your choice.
3. Give the web app `API_URL` and the same `API_KEY`.
4. Collect news on a schedule. [`update-news.yml`](.github/workflows/update-news.yml) does this every three
   hours on GitHub Actions, with Gemma 4 on the same machine, and needs the repository secret
   `DATABASE_URL`. Anywhere else, run `crypto-news ingest --every 180`.

On a single server, `docker compose up -d` with the `.env` file runs everything.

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
uv run crypto-news samples                # or `ingest` for real news
uv run crypto-news serve api
uv run crypto-news serve web              # in a second terminal
uv run crypto-news ask "Any ETF news?"
```

| Workflow | Checks |
|---|---|
| CI | Linting, types, tests, and that a fresh clone starts and shows the sample news |
| Integration | The whole pipeline with real feeds, the real model and a real database |
| Analysis quality | The model must judge at least 10 of 12 labelled articles correctly |

## Disclaimer

Summaries and answers are generated by AI and can be wrong. This is not financial advice.

## License

[MIT](LICENSE)
