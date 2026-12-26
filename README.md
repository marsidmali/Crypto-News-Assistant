# Crypto News Assistant

[![CI](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An AI pipeline that follows crypto news through the day. It collects articles from ten publishers, summarises
them, judges their likely market effect, and answers questions with links to the sources. It runs on open
models with [Ollama](https://ollama.com), using **Gemma 4 12B** by default.

## Features

- **Today in 30 seconds**: a short AI briefing of the most important stories.
- **News feed**: AI summaries with filters by coin, source and sentiment. An event that several sources report
  appears once, with all of them.
- **Search** by words and by meaning, so that "stolen funds" also finds "Coinbase confirms exploit".
- **Sentiment** by coin and over time.
- **Chat assistant** that searches the articles, cites them, looks up live prices and remembers the conversation.
- **Live prices** of the most traded coins in a moving strip, and a lookup for hundreds of others. Each has
  an interactive chart, from 24 hours to a year.
- **JSON API** with interactive documentation.
- **Updates every half hour** during the day, which keep working when a source is down.

## Architecture

```mermaid
flowchart LR
    feeds[RSS feeds] --> job[Scheduled job<br>GitHub Actions]
    gemma[Gemma 4 12B<br>on Ollama] <--> job
    job --> file[(news.json<br>GitHub release)]
    file --> api[FastAPI<br>+ AI agent]
    api <--> db[(PostgreSQL<br>+ pgvector)]
    api <--> llm[Gemma 4]
    api <--> ui[Streamlit]
```

Every half hour from 9:00 to 19:00 Greek time, a job collects the news, analyses it and publishes the result as
one file. Every running copy of the app reads that file by itself, so none of them needs a model or a key to show
the analysed news.

| Component | Technology | Role |
|---|---|---|
| Collector | httpx, feedparser | Reads all feeds concurrently, every half hour |
| Analysis | Pydantic AI, Ollama | Returns a validated summary, sentiment and list of coins, and the briefing |
| Storage | PostgreSQL, pgvector | Articles, embeddings, conversations and usage limits, with versioned migrations |
| Search | Full-text and vector search | Fuses both rankings in one query, favours recent news, and drops weak matches |
| Stories | Embeddings | Groups articles about the same event |
| Market | Binance public market data | Live prices, charts and logos. No key needed, and visitors' browsers never contact it |
| Assistant | Pydantic AI agent | Looks up news and live prices with tools, and cites the articles it used |
| API | FastAPI | Serves the news and the assistant |
| Web app | Streamlit | Uses the API only |

The code is in [`src/crypto_news`](src/crypto_news), with one folder for each part:

| Folder | Content |
|---|---|
| `news` | Collecting, analysing and publishing the news |
| `storage` | The database, its migrations and the search |
| `api` | The JSON API, the assistant and the live prices |
| `web` | The web app |
| `signals` | An experiment on predicting prices, not used by the app |

## Experiment: can a model predict the next move?

[This notebook](notebooks/signals.ipynb) compares logistic regression, CatBoost, an LSTM and a
combination on 60 coins since 2017, always on time that the models have never seen, and after costs.
The result is a clear no: with prices, indicators and the Fear & Greed Index alone, no model knew the
direction reliably or earned more than simply holding the coins. That is why the app shows no trading
signals.

## Quick start

With [Docker](https://docs.docker.com/get-docker/) installed:

```bash
git clone https://github.com/marsidmali/Crypto-News-Assistant.git
cd Crypto-News-Assistant
docker compose up --build
```

Open <http://localhost:8501>. The API documentation is at <http://localhost:8000/docs>.

This shows the latest news with AI summaries. If the published file cannot be reached, the app reads the publishers'
headlines directly.

To analyse the news yourself and use the chat assistant, run the full version. It downloads Gemma 4, about
8 GB, and needs about 16 GB of memory. A graphics card makes it much faster.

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
| `NEWS_URL` | this repository's release | Where the published news is read from |
| `AUTO_REFRESH` | `true` | Look for newer news every 15 minutes |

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

If the host puts idle services to sleep, a page that links to the app can call the web app's `/wake` address,
until it answers with 200. This starts all of them.

The app then keeps itself up to date from the published file. [`update-news.yml`](.github/workflows/update-news.yml)
publishes it, and works in a fork too: set `NEWS_URL` to the fork's release. To collect on your own server
instead, run `crypto-news ingest --every 30`.

On a single server, `docker compose up -d` with the `.env` file runs everything.

## Security and content

- Article text is treated as untrusted. The agent has read-only tools, links written by the model are
  removed, and sources come from the database.
- Publishers' articles are never stored or published in full. The published file holds only headlines, links and
  generated summaries.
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
uv run crypto-news refresh                # read today's news, or `ingest` to collect it yourself
uv run crypto-news serve api
uv run crypto-news serve web              # in a second terminal
uv run crypto-news ask "Any ETF news?"
```

| Workflow | Purpose |
|---|---|
| Update news | Collects, analyses and publishes the news every half hour |
| CI | Linting, types, tests, and that a fresh clone starts and shows real news |
| Integration | The whole pipeline with real feeds, the real model and a real database |
| Analysis quality | The model must judge at least 17 of 19 labelled articles correctly |
| Signals experiment | Downloads the prices, trains all models and fills in the notebook. Started by hand |

## Disclaimer

Summaries and answers are generated by AI and can be wrong. This is not financial advice.

## License

[MIT](LICENSE)
