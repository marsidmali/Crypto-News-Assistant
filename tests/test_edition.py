import asyncio
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from conftest import MakeArticle, TopicEmbedder

from crypto_news.config import Settings
from crypto_news.models import ArticleAnalysis, Briefing, FeedStatus, RunReport
from crypto_news.news import edition
from crypto_news.news.edition import Edition, export_edition, import_edition, refresh
from crypto_news.storage.store import Store


@pytest.fixture
def headlines(monkeypatch: pytest.MonkeyPatch) -> list[Settings]:
    """Records when the app falls back to collecting the headlines itself."""
    calls: list[Settings] = []

    async def collect(settings: Settings, store: Store, **options: Any) -> None:
        calls.append(settings)

    monkeypatch.setattr(edition, "ingest", collect)
    return calls


def published(store: Store, make_article: MakeArticle, *, age_hours: float = 1) -> Edition:
    store.add([make_article("a", age_hours=age_hours), make_article("not-analysed")])
    store.save_analysis("a", ArticleAnalysis(summary="Up.", sentiment="bullish", coins=["BTC"]))
    feeds = [FeedStatus(source="CoinDesk", articles=2)]
    store.save_run(
        RunReport(finished_at=datetime.now(UTC), new_articles=2, analysed=1, feeds=feeds)
    )
    result = export_edition(store)
    assert result
    store.prune(0)
    store._rows("DELETE FROM runs")
    return result


def serving(content: str, status: int = 200) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _: httpx.Response(status, text=content))


def read(store: Store, transport: httpx.MockTransport) -> None:
    asyncio.run(refresh(Settings(llm_model="test"), store, TopicEmbedder(), transport))


def test_another_installation_shows_the_published_news(
    store: Store, make_article: MakeArticle, headlines: list[Settings]
) -> None:
    edition_ = published(store, make_article)
    for _ in range(2):
        read(store, serving(edition_.model_dump_json()))
    [article] = store.articles()
    assert (article.summary, article.sentiment, article.coins) == ("Up.", "bullish", ["BTC"])
    assert store.last_run() == edition_.report
    assert store.without_embedding() == []
    assert headlines == []


def test_a_new_analysis_replaces_the_older_one(
    store: Store, make_article: MakeArticle, headlines: list[Settings]
) -> None:
    edition_ = published(store, make_article)
    read(store, serving(edition_.model_dump_json()))
    edition_.articles[0].sentiment = "bearish"
    read(store, serving(edition_.model_dump_json()))
    assert [article.sentiment for article in store.articles()] == ["bearish"]
    assert store.without_embedding() == []
    assert import_edition(store, edition_, 14) == 0  # Unchanged ones are left alone.


def test_the_published_file_has_no_text_from_the_publishers(
    store: Store, make_article: MakeArticle
) -> None:
    content = published(store, make_article).model_dump_json()
    assert "Up." in content
    assert "An excerpt" not in content and "not-analysed" not in content


@pytest.mark.parametrize(("content", "status"), [("", 404), ("<html>", 200), ("{}", 200)])
def test_without_a_published_file_the_headlines_are_collected(
    store: Store, headlines: list[Settings], content: str, status: int
) -> None:
    read(store, serving(content, status))
    assert [settings.llm_model for settings in headlines] == [None]


def test_an_old_file_is_topped_up_with_headlines(
    store: Store, make_article: MakeArticle, headlines: list[Settings]
) -> None:
    read(store, serving(published(store, make_article, age_hours=50).model_dump_json()))
    assert len(store.articles()) == 1
    assert len(headlines) == 1


def test_each_run_adds_to_the_earlier_ones(
    store: Store, make_article: MakeArticle, headlines: list[Settings]
) -> None:
    """Every scheduled run starts with an empty database and the file of the previous run."""
    content, shown = "", []
    for number, title in enumerate(["Bitcoin rallies", "Ethereum upgrade", ""]):
        store._rows("TRUNCATE articles, runs")
        if content:
            read(store, serving(content))
        briefing = None
        if title:
            store.add([make_article(f"run-{number}", title, age_hours=3 - number)])
            store.save_analysis(
                f"run-{number}", ArticleAnalysis(summary="Up.", sentiment="bullish", coins=[])
            )
            briefing = Briefing(overview=title, topics=[])
        now = datetime.now(UTC)
        store.save_run(
            RunReport(finished_at=now, new_articles=1, analysed=1, feeds=[], briefing=briefing)
        )
        result = export_edition(store)
        assert result
        content = result.model_dump_json()
        shown.append(sorted(article.id for article in result.articles))
    assert shown == [["run-0"], ["run-0", "run-1"], ["run-0", "run-1"]]
    assert result.report.briefing and result.report.briefing.overview == "Ethereum upgrade"


def test_nothing_is_exported_before_the_first_run(store: Store) -> None:
    assert export_edition(store) is None
