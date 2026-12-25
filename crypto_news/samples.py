"""Invented articles that show what the app does without a model or a network."""

import json
from datetime import UTC, datetime, timedelta
from importlib.resources import files

from crypto_news.models import Article, ArticleAnalysis, FeedStatus, RunReport
from crypto_news.store import Store

SAMPLE_PREFIX = "sample-"


def add_samples(store: Store) -> int:
    """Add the sample articles to an empty database, and return how many were added."""
    if store.articles(limit=1):
        return 0
    now = datetime.now(UTC)
    samples = json.loads((files("crypto_news") / "samples.json").read_text(encoding="utf-8"))
    for number, sample in enumerate(samples, start=1):
        article = Article(
            id=f"{SAMPLE_PREFIX}{number}",
            url=f"https://example.com/sample-{number}",
            title=sample["title"],
            source=sample["source"],
            published_at=now - timedelta(hours=sample["hours_ago"]),
            excerpt=sample["summary"],
        )
        store.add([article])
        store.save_analysis(article.id, ArticleAnalysis.model_validate(sample))
    count = len(samples)
    feeds = [FeedStatus(source="Sample news", articles=count)]
    store.save_run(
        RunReport(finished_at=now, new_articles=count, analysed=count, feeds=feeds, sample=True)
    )
    return count
