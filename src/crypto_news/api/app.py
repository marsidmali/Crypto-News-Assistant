"""The backend: a JSON API over the news and the assistant. Interactive docs are at /docs."""

import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from crypto_news.api.assistant import MAX_QUESTION_LENGTH, Answer, AssistantError
from crypto_news.api.market import LOGO_SECONDS, History, Period, Quote
from crypto_news.api.service import NewsService, QuestionLimitError
from crypto_news.config import bootstrap
from crypto_news.models import Article, Briefing, RunReport, Sentiment, Story, group_stories
from crypto_news.news.edition import BRIEFING_LIFETIME
from crypto_news.storage.store import DaySentiment, Filters, Overview, Store


class Health(BaseModel):
    status: str
    questions_enabled: bool
    last_run: RunReport | None


class Stories(BaseModel):
    total: int
    stories: list[Story]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    conversation_id: UUID | None = None


class ChatAnswer(Answer):
    conversation_id: UUID


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = bootstrap()
    with Store(settings.database_url) as store:
        store.migrate()
        service = app.state.service = NewsService(settings, store)
        tasks = [asyncio.create_task(asyncio.to_thread(service.engine.prepare))]
        if settings.auto_refresh:
            tasks.append(asyncio.create_task(service.keep_fresh()))
        yield
        for task in tasks:
            task.cancel()


app = FastAPI(title="Crypto News Assistant", version="2.0.0", lifespan=_lifespan)


def _service(request: Request) -> NewsService:
    service: NewsService = request.app.state.service
    return service


Service = Annotated[NewsService, Depends(_service)]


def _filters(
    coin: str | None = None,
    source: str | None = None,
    sentiment: Sentiment | None = None,
    hours: Annotated[int, Query(ge=1, le=24 * 365)] = 24,
) -> Filters:
    since = datetime.now(UTC) - timedelta(hours=hours)
    return Filters(since=since, source=source, sentiment=sentiment, coin=coin)


ArticleFilters = Annotated[Filters, Depends(_filters)]


def _check_key(service: Service, x_api_key: Annotated[str, Header()] = "") -> None:
    """Questions cost money or quota, so a key can restrict them to our own web app."""
    expected = service.settings.api_key
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "A valid X-API-Key header is required.")


@app.get("/health")
def health(service: Service) -> Health:
    return Health(
        status="ok",
        questions_enabled=bool(service.settings.llm_model),
        last_run=service.store.last_run(),
    )


SearchText = Annotated[
    str | None, Query(max_length=200, description="Rank by relevance to this text")
]


@app.get("/articles")
def articles(
    service: Service,
    filters: ArticleFilters,
    q: SearchText = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> list[Article]:
    if q and q.strip():
        return service.engine.search(q, filters, limit=limit)
    return service.store.articles(filters, limit=limit)


@app.get("/stories")
def stories(
    service: Service,
    filters: ArticleFilters,
    q: SearchText = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 20,
) -> Stories:
    """Articles grouped by event, so that a story from many sources appears once."""
    found = articles(service, filters, q, limit=1000 if not (q and q.strip()) else 100)
    grouped = group_stories(found)
    return Stories(total=len(grouped), stories=grouped[:limit])


@app.get("/briefing")
def briefing(service: Service) -> Briefing | None:
    return service.store.last_briefing(datetime.now(UTC) - BRIEFING_LIFETIME)


@app.get("/market")
def market(service: Service) -> list[Quote]:
    """The most traded coins, with their charts over 24 hours."""
    return service.market.top()


@app.get("/market/coins")
def market_coins(service: Service) -> list[Quote]:
    """All coins by trading volume, without charts."""
    return service.market.coins()


@app.get("/market/coins/{symbol}")
def market_history(service: Service, symbol: str, period: Period = "day") -> History:
    """A coin's price over a period, with times."""
    history = service.market.history(symbol, period)
    if not history:
        raise HTTPException(404, "There is no chart of this coin right now.")
    return history


@app.get("/market/logos/{symbol}", response_class=Response)
def market_logo(service: Service, symbol: str) -> Response:
    """A coin's logo, so that browsers do not have to load it from Binance."""
    logo = service.market.logo(symbol)
    if not logo:
        raise HTTPException(404, "There is no logo of this coin.")
    headers = {"Cache-Control": f"public, max-age={LOGO_SECONDS}"}
    return Response(logo.content, media_type=logo.media_type, headers=headers)


@app.get("/trend")
def trend(service: Service, filters: ArticleFilters) -> list[DaySentiment]:
    return service.store.trend(filters)


@app.get("/overview")
def overview(service: Service, filters: ArticleFilters) -> Overview:
    return service.store.overview(filters)


@app.post("/ask", dependencies=[Depends(_check_key)])
async def ask(body: Question, service: Service) -> ChatAnswer:
    try:
        conversation_id, answer = await service.ask(body.question, body.conversation_id)
    except QuestionLimitError as error:
        raise HTTPException(429, str(error)) from error
    except AssistantError as error:
        raise HTTPException(503, str(error)) from error
    return ChatAnswer(conversation_id=conversation_id, **answer.model_dump())
