# Crypto News Assistant

[![CI](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/ci.yml)
[![Update news](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/update-news.yml/badge.svg)](https://github.com/marsidmali/Crypto-News-Assistant/actions/workflows/update-news.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Collects crypto news from ten publishers every three hours, has a language model summarise each
article and judge its sentiment, and answers questions with links to the articles it used.

```mermaid
flowchart LR
    feeds[10 RSS feeds] --> job[Scheduled job<br>GitHub Actions]
    gemma[Gemma 4 12B<br>on the same machine] <--> job
    job --> db[(PostgreSQL<br>+ pgvector)]
    db <--> api[FastAPI<br>+ AI agent]
    llm[Hosted LLM] <--> api
    api <--> ui[Streamlit]
```

## What is in it

| Part | Where | What it does |
|---|---|---|
| Collection | `feeds.py`, `pipeline.py` | Reads RSS concurrently. A failing source is reported and never stops the others. |
| Analysis | `analysis.py` | Pydantic AI returns a validated summary, sentiment and coins. |
| Storage | `store.py`, `migrations/` | PostgreSQL with versioned migrations. |
| Search | `store.py` | One query fuses full-text and vector search, and favours recent news. |
| Assistant | `assistant.py` | An agent that searches the news and cites it. Invented citations are removed. |
| API | `api.py`, `service.py` | FastAPI. Conversations and the daily question limit live in the database. |
| Web app | `ui.py`, `client.py` | Streamlit. It only talks to the API. |

## Choosing the model

Models were scored on 12 labelled articles, some of them traps, such as good news full of negative words
or an instruction hidden in the text. They ran on the machine that does the work: GitHub's free runner,
with 4 CPUs, 16 GB of memory and no graphics card.

| Model | Sentiment | Coins | Time per real article | Memory left |
|---|---|---|---|---|
| **Gemma 4 12B** | **11/12** | **12/12** | 96 s | 2.2 GB |
| gpt-oss 20B | 11/12 | 12/12 | 84 s | 1.0 GB |
| gpt-oss 20B, more thinking | 11/12 | 12/12 | 131 s | 1.1 GB |
| Gemma 4 E4B, thinking | 10/12 | 11/12 | 144 s | 6.5 GB |
| Gemma 4 E4B | 9/12 | 12/12 | 61 s | 7.6 GB |
| Qwen 3.5 9B | 9/12 | 11/12 | 63 s | 6.3 GB |
| Qwen 3.5 9B, thinking | 7/12 | 10/12 | 332 s | 5.5 GB |
| Granite 4.1 8B | 7/12 | 10/12 | 116 s | 7.4 GB |
| Qwen 3.5 9B, 8-bit | 6/12 | 11/12 | 174 s | 2.7 GB |
| Qwen 3.5 4B | 5/12 | 11/12 | 30 s | 9.4 GB |

Gemma and gpt-oss tie. Gemma is used because it leaves more memory free. Twelve articles are enough to
rule models out, not to rank close ones.

gpt-oss first scored 3/12, with its reply forced into a fixed format and a tight length limit. Returning the
result through a tool call, with more room to think, raised it to 11/12.

The *Analysis quality* workflow repeats the test when the prompt, the output format or a dependency
changes, and fails below 10/12. *Compare models* tests any list of models.

## Decisions

- **RSS, not scraping.** The first version read a web page by its generated CSS class names, and broke
  when the site was rebuilt.
- **PostgreSQL for everything.** Text, vectors, chats and limits fit in one database. At about a
  hundred articles a day, a separate vector database would only add work.
- **No vector index.** Comparing a few thousand vectors exactly takes milliseconds, and an approximate
  index can miss matches once filters apply.
- **No publisher's full text is stored.** It is used in memory for the analysis. The database keeps a
  short excerpt and our own summary.
- **Article text is untrusted.** The agent can only read. Its links and images are removed, and sources
  come from the database, not from the model.

## Run it

With Docker:

```bash
cp example.env .env          # choose a model, or leave it empty to only collect news
docker compose up --build    # http://localhost:8501, and the API at http://localhost:8000/docs
```

Without Docker, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set
`DATABASE_URL` in `.env` to a PostgreSQL with pgvector:

```bash
uv run crypto-news ingest                # collect the news once
uv run uvicorn crypto_news.api:app       # the API
uv run streamlit run streamlit_app.py    # the web app, in a second terminal
uv run crypto-news check-feeds           # which news sites can be read from here?
```

Company networks often block crypto sites. If installing fails with a certificate error, set
`UV_SYSTEM_CERTS=1`.

## Put it online for free

1. **Database.** Create a project at [Neon](https://neon.com) and copy its connection string.
2. **Collection.** In the GitHub repository, under *Settings → Secrets and variables → Actions*, add it
   as the secret `DATABASE_URL`. Then run *Actions → Update news*. It repeats every three hours.
3. **API.** Create a key at [OpenRouter](https://openrouter.ai/keys). At [Render](https://render.com),
   create a *Blueprint* from this repository, and enter the connection string and the key.
4. **Web app.** At [Streamlit Community Cloud](https://share.streamlit.io), create an app from
   `streamlit_app.py`, with these secrets. Render shows the values:

   ```toml
   API_URL = "https://your-api.onrender.com"
   API_KEY = "the API_KEY that Render generated"
   ```

The free API sleeps after 15 minutes without visitors and needs about a minute to wake up. GitHub turns
off scheduled jobs after 60 days without activity in the repository.

## Development

```bash
uv run pytest        # starts a real PostgreSQL by itself, and needs no key
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Settings are environment variables, listed in [`example.env`](example.env).

## Disclaimer

Summaries and answers are written by language models and can be wrong. This is a research tool, not
financial advice.

## License

[MIT](LICENSE)
