"""JSON API over the same news and assistant as the web app. Interactive docs are at /docs."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from crypto_news.assistant import MAX_QUESTION_LENGTH, Answer, AssistantError, Conversation
from crypto_news.config import bootstrap
from crypto_news.models import Article, RunReport, Sentiment
from crypto_news.service import NewsService, QuestionLimitError


class Health(BaseModel):
    status: str
    last_run: RunReport | None


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.service = NewsService(bootstrap())
    yield


app = FastAPI(title="Crypto News Assistant", version="2.0.0", lifespan=_lifespan)


def _service(request: Request) -> NewsService:
    service: NewsService = request.app.state.service
    return service


Service = Annotated[NewsService, Depends(_service)]


@app.get("/health")
def health(service: Service) -> Health:
    service.refresh()
    return Health(status="ok", last_run=service.store.last_run())


@app.get("/articles")
def articles(
    service: Service,
    q: Annotated[str | None, Query(description="Rank by relevance to this text")] = None,
    coin: str | None = None,
    source: str | None = None,
    sentiment: Sentiment | None = None,
    hours: Annotated[int, Query(ge=1, le=24 * 365)] = 24,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[Article]:
    service.refresh()
    since = datetime.now(UTC) - timedelta(hours=hours)
    if q:
        return service.engine.search(
            q, limit=limit, since=since, source=source, sentiment=sentiment, coin=coin
        )
    return service.store.articles(
        since=since, source=source, sentiment=sentiment, coin=coin, limit=limit
    )


@app.post("/ask")
async def ask(body: Question, service: Service) -> Answer:
    try:
        return await service.ask(body.question, Conversation())
    except QuestionLimitError as error:
        raise HTTPException(429, str(error)) from error
    except AssistantError as error:
        raise HTTPException(503, str(error)) from error
