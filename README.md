# Crypto News Assistant

[![CI](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml)
[![Update news](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/update-news.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/update-news.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Collects crypto news from ten publishers every hour, has a language model summarise each article and
judge its sentiment, and answers your questions with links to the articles it used.

- **News page**: search, filter by coin, source and sentiment, and see which coins get good or bad news.
- **Ask page**: a chat assistant that looks up the collected news and cites it.
- **JSON API**: the same data and assistant for other programs.

It works with OpenAI, Anthropic, or Ollama models, either in Ollama's cloud or on your computer.
Without any model it still collects, lists and searches news.

## How it works

```mermaid
flowchart LR
    feeds[RSS feeds] --> job[Hourly GitHub Actions job]
    llm[Language model] <--> job
    job -->|publishes news.db| branch[(data branch)]
    branch --> ui[Streamlit web app]
    llm <--> ui
    ui --> you((You))
```

| Part | Where | What it does |
|---|---|---|
| Feeds | `crypto_news/feeds.py` | Reads RSS. A failing source is reported and never stops the others. |
| Analysis | `crypto_news/analysis.py` | Pydantic AI returns a validated summary, sentiment and coins. |
| Storage | `crypto_news/store.py` | One SQLite file with a full-text index and embeddings. |
| Search | `crypto_news/search.py` | Combines keyword and meaning-based results, and prefers fresh news. |
| Assistant | `crypto_news/assistant.py` | Pydantic AI agent that searches the news and cites it. |
| Interfaces | `crypto_news/ui.py`, `api.py`, `cli.py` | Streamlit, FastAPI and the command line. |

The database holds short excerpts and summaries, not the publishers' full articles, because it is
public.

## Run it on your computer

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/marsidmali/Crypto-News-Assistant.git
cd Crypto-News-Assistant
cp example.env .env                       # then set LLM_MODEL and its key
uv run crypto-news ingest                 # collect the news once
uv run streamlit run streamlit_app.py     # open the web app
```

Other commands:

```bash
uv run crypto-news ask "Any ETF news?"    # ask from the command line
uv run crypto-news check-feeds            # which sources can be read from here?
uv run crypto-news ingest --every 60      # keep collecting, every 60 minutes
uv run uvicorn crypto_news.api:app        # the API, documented at http://localhost:8000/docs
docker compose up --build                 # collector, web app and API together
```

Company networks often block crypto sites. `check-feeds` then shows errors for most sources. If
installing fails with a certificate error, set `UV_SYSTEM_CERTS=1`.

## Put it online for free

**1. Turn on the hourly job.** In the GitHub repository, open *Settings → Secrets and variables →
Actions* and add:

- a **variable** `LLM_MODEL`, for example `ollama:gpt-oss:120b` or `openai:gpt-6-luna`
- a **secret** with the matching key: `OLLAMA_API_KEY`, `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`

Then open *Actions → Update news → Run workflow*. This creates the `data` branch. From then on it
runs every hour.

**2. Publish the web app.** Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with
GitHub, choose *Create app*, and select this repository, the `main` branch and `streamlit_app.py`.
Under *Advanced settings → Secrets*, paste:

```toml
SNAPSHOT_URL = "https://raw.githubusercontent.com/marsidmali/Crypto-News-Assistant/data/news.db"
LLM_MODEL = "ollama:gpt-oss:120b"
OLLAMA_API_KEY = "your key"
```

You get a public `https://….streamlit.app` address.

Good to know:

- **Cost**: anyone with the address can ask questions on your key. The app stops at
  `QUESTIONS_PER_DAY`, but that count restarts with the app, so also set a spending limit at your
  model provider.
- **Sleep**: Streamlit puts an app to sleep after 12 hours without visitors. The next visitor wakes it.
- **Pauses**: GitHub turns off scheduled jobs in public repositories after 60 days without activity,
  and may delay them when busy. You can turn the job on again on the *Actions* page.

## Put it on a server

`docker compose up -d --build` runs everything on one machine, such as an AWS Lightsail or EC2
instance. It collects by itself, so it needs no GitHub job and no `SNAPSHOT_URL`. Put a reverse proxy
with HTTPS in front of port 8501. The API is only reachable from the machine itself, because it has
no login.

## Settings

Settings are environment variables. [`example.env`](example.env) lists them all.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

The tests need no network and no API key. What they cannot cover, the *Live check* workflow does: on
every push to a branch it reads all the real feeds and, if a model is set up, has it analyse five
articles and answer a question.

## Disclaimer

The summaries and answers are written by a language model and can be wrong. This is a research tool,
not financial advice.

## License

[MIT](LICENSE)
