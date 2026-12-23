import asyncio
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from conftest import MakeArticle, TopicEmbedder
from numpy.typing import NDArray

from crypto_news import cli
from crypto_news.config import Settings, get_settings
from crypto_news.models import ArticleAnalysis, FeedStatus, FetchedArticle, RunReport
from crypto_news.pipeline import PARALLEL_ANALYSES, NoNewsSourceError, ingest
from crypto_news.store import Store


def settings(tmp_path: Path, **fields: object) -> Settings:
    values = {"database_path": tmp_path / "news.db", "llm_model": "test", **fields}
    return Settings.model_validate(values)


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


def test_a_run_stores_analyses_and_embeds_once(tmp_path: Path, make_article: MakeArticle) -> None:
    config, analyst = settings(tmp_path), Analyst()
    fetch = fetching(make_article("a"), make_article("b"))
    first = asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    second = asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))

    assert (first.new_articles, first.analysed) == (2, 2)
    assert (second.new_articles, second.analysed) == (0, 0)
    assert sorted(analyst.calls) == ["a", "b"]
    store = Store(config.database_path)
    assert {a.summary for a in store.articles()} == {"About a", "About b"}
    assert len(store.embeddings()[0]) == 2
    assert store.last_run() == second


def test_the_analysis_limit_favours_new_articles_and_catches_up_later(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    config, analyst = settings(tmp_path, max_analyses_per_run=1), Analyst()
    fetch = fetching(make_article("older", age_hours=5), make_article("newer"))
    for _ in range(3):
        asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    assert analyst.calls == ["newer", "older"]


def test_articles_past_retention_are_never_stored_or_paid_for(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    config, analyst = settings(tmp_path, retention_days=7), Analyst()
    fetch = fetching(make_article("ancient", age_hours=24 * 30), make_article("fresh"))
    report = asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    assert report.new_articles == 1
    assert analyst.calls == ["fresh"]


def test_one_failed_analysis_does_not_stop_the_rest(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    config, analyst = settings(tmp_path), Analyst(failing=["a0"])
    fetch = fetching(*(make_article(f"a{i}", age_hours=i + 1) for i in range(7)))
    report = asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    assert (report.analysed, report.analysis_error) == (6, None)


def test_analysis_stops_when_a_whole_batch_fails(tmp_path: Path, make_article: MakeArticle) -> None:
    ids = [f"a{i:02}" for i in range(20)]
    config, analyst = settings(tmp_path), Analyst(failing=ids)
    fetch = fetching(*(make_article(i) for i in ids))
    report = asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    assert len(analyst.calls) == PARALLEL_ANALYSES
    assert report.analysis_error == "RuntimeError: no credit left"
    assert report.new_articles == 20


def test_analysis_keeps_what_is_done_when_its_time_is_up(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    async def slow(article: FetchedArticle, model: str) -> ArticleAnalysis:
        await asyncio.sleep(0.2)
        return ArticleAnalysis(summary="Done", sentiment="neutral", coins=[])

    config = settings(tmp_path, max_analysis_minutes=0.1 / 60)
    fetch = fetching(*(make_article(f"a{i}") for i in range(PARALLEL_ANALYSES + 1)))
    report = asyncio.run(ingest(config, fetch=fetch, analyse=slow, embedder=TopicEmbedder()))
    assert (report.analysed, report.analysis_error) == (PARALLEL_ANALYSES, None)


def test_analysis_keeps_to_the_rate_the_provider_allows(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    config = settings(tmp_path, max_analyses_per_minute=PARALLEL_ANALYSES * 60 / 0.3)
    fetch = fetching(*(make_article(f"a{i}") for i in range(PARALLEL_ANALYSES * 2)))
    start = time.monotonic()
    report = asyncio.run(ingest(config, fetch=fetch, analyse=Analyst(), embedder=TopicEmbedder()))
    assert report.analysed == PARALLEL_ANALYSES * 2
    assert time.monotonic() - start >= 0.28


def test_without_a_model_the_news_is_still_collected(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    config, analyst = settings(tmp_path, llm_model=None), Analyst()
    fetch = fetching(make_article("a"))
    asyncio.run(ingest(config, fetch=fetch, analyse=analyst, embedder=TopicEmbedder()))
    assert analyst.calls == []
    assert [a.text for a in Store(config.database_path).articles()] == ["An excerpt"]


def test_a_failing_embedding_model_does_not_fail_the_run(
    tmp_path: Path, make_article: MakeArticle
) -> None:
    class BrokenEmbedder:
        def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
            raise OSError("download blocked")

    config = settings(tmp_path)
    fetch = fetching(make_article("a"))
    report = asyncio.run(ingest(config, fetch=fetch, analyse=Analyst(), embedder=BrokenEmbedder()))
    assert report.new_articles == 1


def test_the_run_fails_when_no_feed_can_be_read(tmp_path: Path) -> None:
    with pytest.raises(NoNewsSourceError):
        asyncio.run(ingest(settings(tmp_path), fetch=fetching(error="HTTP 403")))


@pytest.mark.parametrize("readable", [True, False])
def test_the_command_reports_failure_to_the_scheduler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_article: MakeArticle,
    capsys: pytest.CaptureFixture[str],
    readable: bool,
) -> None:
    async def run(config: Settings) -> RunReport:
        fetch = fetching(make_article("a"), error=None if readable else "HTTP 403")
        return await ingest(config, fetch=fetch, analyse=Analyst(), embedder=TopicEmbedder())

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "news.db"))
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
