"""The edition: a public file with the analysed news, which every installation can read."""

import logging
from datetime import UTC, datetime, timedelta

import httpx
from pydantic import BaseModel

from crypto_news.config import Settings
from crypto_news.models import Article, ArticleAnalysis, RunReport
from crypto_news.news.pipeline import embed_new, ingest
from crypto_news.storage.search import Embedder
from crypto_news.storage.store import Filters, Store

logger = logging.getLogger(__name__)

FRESH = timedelta(hours=24)
BRIEFING_LIFETIME = timedelta(hours=36)
MAX_ARTICLES = 100_000


class Edition(BaseModel):
    report: RunReport
    articles: list[Article]


def export_edition(store: Store) -> Edition | None:
    """The analysed articles, without the publishers' excerpts. None if nothing was collected."""
    report = store.last_run()
    if not report:
        return None
    articles = [
        a.model_copy(update={"excerpt": "", "story_id": None})
        for a in store.articles()
        if a.summary
    ]
    if not report.briefing:
        briefing = store.last_briefing(datetime.now(UTC) - BRIEFING_LIFETIME)
        report = report.model_copy(update={"briefing": briefing})
    return Edition(report=report, articles=articles)


def download_edition(url: str, transport: httpx.BaseTransport | None = None) -> Edition:
    with httpx.Client(timeout=30, follow_redirects=True, transport=transport) as client:
        response = client.get(url)
    response.raise_for_status()
    return Edition.model_validate_json(response.content)


def _analysis(article: Article) -> ArticleAnalysis | None:
    """None if the article is not analysed yet."""
    if article.summary is None or article.sentiment is None:
        return None
    return ArticleAnalysis.model_validate(article.model_dump())


def import_edition(store: Store, edition: Edition, retention_days: int) -> int:
    """Store the articles that are new or have a new analysis, and return how many."""
    known = {article.id: _analysis(article) for article in store.articles(limit=MAX_ARTICLES)}
    oldest = datetime.now(UTC) - timedelta(days=retention_days)
    articles = [
        a
        for a in edition.articles
        if (analysis := _analysis(a))
        and known.get(a.id) != analysis
        and a.published_at > oldest
        and a.url.startswith("http")
    ]
    store.add(articles)
    for article in articles:
        if analysis := _analysis(article):
            store.save_analysis(article.id, analysis)
    last = store.last_run()
    if not last or last.finished_at < edition.report.finished_at:
        store.save_run(edition.report)
    return len(articles)


async def refresh(
    settings: Settings,
    store: Store,
    embedder: Embedder | None,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Read the published edition. Without a current one, collect the headlines directly."""
    try:
        edition = download_edition(settings.news_url, transport)
        count = import_edition(store, edition, settings.retention_days)
        logger.info("%d new articles in the edition", count)
        store.prune(settings.retention_days)
        if embedder:
            embed_new(store, embedder)
    except (httpx.HTTPError, ValueError) as error:
        logger.warning("No edition: %s", error)
    if not store.articles(Filters(since=datetime.now(UTC) - FRESH), limit=1):
        headlines_only = settings.model_copy(update={"llm_model": None})
        await ingest(headlines_only, store, embedder=embedder)
