import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import MakeArticle, TopicEmbedder
from numpy.typing import NDArray

from crypto_news import cli
from crypto_news.config import Settings, get_settings
from crypto_news.models import (
    ArticleAnalysis,
    Briefing,
    Coin,
    FeedStatus,
    FetchedArticle,
    RunReport,
    Story,
)
from crypto_news.pipeline import PARALLEL_ANALYSES, NoNewsSourceError, ingest
from crypto_news.store import Store


def settings(**fields: object) -> Settings:
    return Settings.model_validate({"llm_model": "test", **fields})


def fetching(*articles: FetchedArticle, error: str | None = None) -> Callable[[], object]:
    async def fetch() -> tuple[list[FeedStatus], list[FetchedArticle]]:
        return [FeedStatus(source="S", articles=len(articles), error=error)], list(articles)

    return fetch


class Analyst:
    def __init__(self, failing: Sequence[str] = ()) -> None:
        self.failing = failing
        self.calls: list[str] = []

    async def __call__(self, article: FetchedArticle, model: str) -> ArticleAnalysis:
        self.calls.append(article.id)
        if article.id in self.failing:
            raise RuntimeError("no credit left")
        return ArticleAnalysis(summary=f"About {article.id}", sentiment="bullish", coins=["BTC"])


def no_coins() -> list[Coin]:
    return []


async def no_briefing(stories: list[Story], model: str) -> None:
    return None


def collect(
    config: Settings, store: Store, fetch: Any, analyse: Any, brief: Any = no_briefing
) -> RunReport:
    embedder = TopicEmbedder()
    return asyncio.run(
        ingest(
            config,
            store,
            fetch=fetch,
            analyse=analyse,
            brief=brief,
            fetch_coins=no_coins,
            embedder=embedder,
        )
    )


def test_a_run_stores_analyses_and_embeds_once(store: Store, make_article: MakeArticle) -> None:
    config, analyst = settings(), Analyst()
    fetch = fetching(make_article("a"), make_article("b"))
    first = collect(config, store, fetch, analyst)
    second = collect(config, store, fetch, analyst)

    assert (first.new_articles, first.analysed) == (2, 2)
    assert (second.new_articles, second.analysed) == (0, 0)
    assert sorted(analyst.calls) == ["a", "b"]
    assert {a.summary for a in store.articles()} == {"About a", "About b"}
    assert store.without_embedding() == []
    assert store.last_run() == second


def test_the_briefing_is_saved_and_its_failure_does_not_fail_the_run(
    store: Store, make_article: MakeArticle
) -> None:
    async def write(stories: list[Story], model: str) -> Briefing:
        return Briefing(overview=f"{len(stories)} story", topics=[])

    async def fail(stories: list[Story], model: str) -> Briefing:
        raise RuntimeError("no credit left")

    since = datetime.now(UTC) - timedelta(hours=1)
    collect(settings(), store, fetching(make_article("a")), Analyst(), write)
    collect(settings(), store, fetching(make_article("b", "Ethereum")), Analyst(), fail)
    briefing = store.last_briefing(since)
    assert briefing and briefing.overview == "1 story"
    assert store.last_briefing(datetime.now(UTC)) is None


def test_the_analysis_limit_favours_new_articles_and_catches_up_later(
    store: Store, make_article: MakeArticle
) -> None:
    config, analyst = settings(max_analyses_per_run=1), Analyst()
    fetch = fetching(make_article("older", age_hours=5), make_article("newer"))
    for _ in range(3):
        collect(config, store, fetch, analyst)
    assert analyst.calls == ["newer", "older"]


def test_articles_past_retention_are_never_stored_or_paid_for(
    store: Store, make_article: MakeArticle
) -> None:
    config, analyst = settings(retention_days=7), Analyst()
    fetch = fetching(make_article("ancient", age_hours=24 * 30), make_article("fresh"))
    report = collect(config, store, fetch, analyst)
    assert report.new_articles == 1
    assert analyst.calls == ["fresh"]


def test_one_failed_analysis_does_not_stop_the_rest(
    store: Store, make_article: MakeArticle
) -> None:
    config, analyst = settings(), Analyst(failing=["a0"])
    fetch = fetching(*(make_article(f"a{i}", age_hours=i + 1) for i in range(7)))
    report = collect(config, store, fetch, analyst)
    assert (report.analysed, report.analysis_error) == (6, None)


def test_analysis_stops_when_a_whole_batch_fails(store: Store, make_article: MakeArticle) -> None:
    ids = [f"a{i:02}" for i in range(20)]
    config, analyst = settings(), Analyst(failing=ids)
    fetch = fetching(*(make_article(i) for i in ids))
    report = collect(config, store, fetch, analyst)
    assert len(analyst.calls) == PARALLEL_ANALYSES
    assert report.analysis_error == "RuntimeError: no credit left"
    assert report.new_articles == 20


def test_analysis_keeps_what_is_done_when_its_time_is_up(
    store: Store, make_article: MakeArticle
) -> None:
    async def slow(article: FetchedArticle, model: str) -> ArticleAnalysis:
        await asyncio.sleep(0.2)
        return ArticleAnalysis(summary="Done", sentiment="neutral", coins=[])

    config = settings(max_analysis_minutes=0.1 / 60)
    fetch = fetching(*(make_article(f"a{i}") for i in range(PARALLEL_ANALYSES + 1)))
    report = collect(config, store, fetch, slow)
    assert (report.analysed, report.analysis_error) == (PARALLEL_ANALYSES, None)


def test_without_a_model_the_news_is_still_collected(
    store: Store, make_article: MakeArticle
) -> None:
    config, analyst = settings(llm_model=None), Analyst()
    fetch = fetching(make_article("a"))
    collect(config, store, fetch, analyst)
    assert analyst.calls == []
    assert [a.text for a in store.articles()] == ["An excerpt"]


def test_a_failing_embedding_model_does_not_fail_the_run(
    store: Store, make_article: MakeArticle
) -> None:
    class BrokenEmbedder:
        def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
            raise OSError("download blocked")

    config = settings()
    fetch = fetching(make_article("a"))
    report = asyncio.run(
        ingest(
            config,
            store,
            fetch=fetch,
            analyse=Analyst(),
            fetch_coins=no_coins,
            embedder=BrokenEmbedder(),
        )
    )
    assert report.new_articles == 1


def test_the_run_fails_when_no_feed_can_be_read(store: Store) -> None:
    with pytest.raises(NoNewsSourceError):
        asyncio.run(ingest(settings(), store, fetch=fetching(error="HTTP 403")))


@pytest.mark.parametrize("readable", [True, False])
def test_the_command_reports_failure_to_the_scheduler(
    tmp_path: Path,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    make_article: MakeArticle,
    capsys: pytest.CaptureFixture[str],
    readable: bool,
) -> None:
    async def run(config: Settings, store: Store) -> RunReport:
        fetch = fetching(make_article("a"), error=None if readable else "HTTP 403")
        return await ingest(
            config,
            store,
            fetch=fetch,
            analyse=Analyst(),
            fetch_coins=no_coins,
            embedder=TopicEmbedder(),
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(cli, "ingest", run)
    monkeypatch.setattr("sys.argv", ["crypto-news", "ingest"])
    get_settings.cache_clear()
    if readable:
        cli.main()
        assert "1 new articles" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit, match="1"):
            cli.main()
    get_settings.cache_clear()
