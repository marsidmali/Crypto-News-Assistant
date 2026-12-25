"""One collection run: fetch, store, analyse, embed, clean up."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import httpx

from crypto_news.analysis import analyse
from crypto_news.briefing import write_briefing
from crypto_news.config import Settings
from crypto_news.feeds import fetch_all
from crypto_news.market import fetch_coins
from crypto_news.models import (
    ArticleAnalysis,
    Briefing,
    Coin,
    FeedStatus,
    FetchedArticle,
    RunReport,
    Story,
    group_stories,
)
from crypto_news.search import Embedder, LocalEmbedder, embedding_text
from crypto_news.store import Filters, Store

logger = logging.getLogger(__name__)

PARALLEL_ANALYSES = 3

Fetch = Callable[[], Awaitable[tuple[list[FeedStatus], list[FetchedArticle]]]]
Analyse = Callable[[FetchedArticle, str], Awaitable[ArticleAnalysis]]
FetchCoins = Callable[[], list[Coin]]
Brief = Callable[[list[Story], str], Awaitable[Briefing | None]]


class NoNewsSourceError(RuntimeError):
    """Every feed failed, which points to a problem on our side, such as the network."""


async def _analyse_new(
    store: Store, articles: list[FetchedArticle], settings: Settings, model: str, analyse: Analyse
) -> tuple[int, str | None]:
    """Analyse articles until all are done or the time is up. Later runs catch up on the rest.

    Returns how many succeeded, and what went wrong if it had to give up.
    """
    done = 0
    deadline = time.monotonic() + settings.max_analysis_minutes * 60
    for start in range(0, len(articles), PARALLEL_ANALYSES):
        if time.monotonic() >= deadline:
            logger.info("Out of time with %d articles left to analyse", len(articles) - start)
            break
        batch = articles[start : start + PARALLEL_ANALYSES]
        results = await asyncio.gather(
            *(analyse(article, model) for article in batch), return_exceptions=True
        )
        errors = []
        for article, result in zip(batch, results, strict=True):
            if isinstance(result, ArticleAnalysis):
                store.save_analysis(article.id, result)
                done += 1
            elif isinstance(result, Exception):
                logger.warning("Could not analyse %s: %s", article.url, result)
                errors.append(result)
            else:
                raise result
        if len(errors) == len(batch):
            # The model itself is unavailable, so the rest would fail too.
            return done, f"{type(errors[0]).__name__}: {errors[0]}"[:300]
    return done, None


def embed_new(store: Store, embedder: Embedder) -> None:
    articles = store.without_embedding()
    if not articles:
        return
    try:
        vectors = embedder.embed([embedding_text(article) for article in articles])
    except Exception:
        logger.exception("Could not embed %d articles", len(articles))
        return
    store.save_embeddings([article.id for article in articles], vectors)
    store.assign_stories()


async def _brief(store: Store, model: str, brief: Brief) -> Briefing | None:
    since = datetime.now(UTC) - timedelta(days=1)
    analysed = [article for article in store.articles(Filters(since=since)) if article.summary]
    try:
        return await brief(group_stories(analysed), model)
    except Exception:
        logger.exception("Could not write the briefing")
        return None


async def ingest(
    settings: Settings,
    store: Store,
    *,
    fetch: Fetch = fetch_all,
    analyse: Analyse = analyse,
    brief: Brief = write_briefing,
    fetch_coins: FetchCoins = fetch_coins,
    embedder: Embedder | None = None,
) -> RunReport:
    statuses, fetched = await fetch()
    if all(status.error for status in statuses):
        raise NoNewsSourceError("No feed could be read. Is the network blocking news sites?")

    # Expired articles that a feed still lists would be analysed again after every clean-up.
    oldest = datetime.now(UTC) - timedelta(days=settings.retention_days)
    articles = {a.id: a for a in fetched if a.published_at > oldest}
    new_articles = store.add(articles.values())

    analysed, analysis_error = 0, None
    if settings.llm_model:
        known = store.analysed_ids()
        waiting = [article for id_, article in articles.items() if id_ not in known]
        waiting.sort(key=lambda article: article.published_at, reverse=True)
        analysed, analysis_error = await _analyse_new(
            store,
            waiting[: settings.max_analyses_per_run],
            settings,
            settings.llm_model,
            analyse,
        )
    if settings.embeddings_enabled:
        embed_new(store, embedder or LocalEmbedder())

    briefing = (
        await _brief(store, settings.llm_model, brief) if analysed and settings.llm_model else None
    )

    try:
        store.save_coins(await asyncio.to_thread(fetch_coins))
    except (httpx.HTTPError, ValueError, KeyError) as error:
        logger.warning("Could not update the list of coins: %s", error)

    store.prune(settings.retention_days)
    report = RunReport(
        finished_at=datetime.now(UTC),
        new_articles=new_articles,
        analysed=analysed,
        analysis_error=analysis_error,
        feeds=statuses,
        briefing=briefing,
    )
    store.save_run(report)
    return report
