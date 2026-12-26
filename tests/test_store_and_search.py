from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import MakeArticle, TopicEmbedder
from numpy.typing import NDArray

from crypto_news.models import Article, ArticleAnalysis, group_stories
from crypto_news.storage.search import SearchEngine, embedding_text
from crypto_news.storage.store import Filters, Overview, Store


def analysis(**fields: object) -> ArticleAnalysis:
    values = {"summary": "A summary", "sentiment": "neutral", "coins": [], **fields}
    return ArticleAnalysis.model_validate(values)


def ids(articles: list[Article]) -> list[str]:
    return [article.id for article in articles]


def embed_all(store: Store) -> None:
    articles = store.without_embedding()
    vectors = TopicEmbedder().embed([embedding_text(a) for a in articles])
    store.save_embeddings([a.id for a in articles], vectors)


def test_adding_the_same_article_twice_stores_it_once(
    store: Store, make_article: MakeArticle
) -> None:
    assert store.add([make_article("a"), make_article("b")]) == 2
    assert store.add([make_article("b"), make_article("c")]) == 1
    assert len(store.articles()) == 3


def test_the_full_article_text_is_never_stored(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", body="the publishers copyrighted text")])
    assert store.search("copyrighted", None) == []
    assert "copyrighted" not in str(store._rows("SELECT * FROM articles"))


def test_filters_combine(store: Store, make_article: MakeArticle) -> None:
    store.add(
        [
            make_article("match"),
            make_article("old", age_hours=100),
            make_article("other-coin"),
            make_article("other-source", source="Decrypt"),
        ]
    )
    for article_id in ("match", "old", "other-source"):
        store.save_analysis(article_id, analysis(sentiment="bullish", coins=["$btc"]))
    store.save_analysis("other-coin", analysis(sentiment="bullish", coins=["WBTC"]))

    since = datetime.now(UTC) - timedelta(hours=24)
    filters = Filters(since=since, source="CoinDesk", sentiment="bullish", coin="btc")
    found = store.articles(filters)
    assert [a.id for a in found] == ["match"]
    assert found[0].coins == ["BTC"]


def test_prune_removes_old_articles(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("old", "Bitcoin", age_hours=24 * 15), make_article("new", "Bitcoin")])
    assert store.prune(retention_days=14) == 1
    assert ids(store.search("bitcoin", None)) == ["new"]


def test_analysis_is_searchable_and_resets_the_embedding(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a")])
    embed_all(store)
    assert store.without_embedding() == []

    store.save_analysis("a", analysis(summary="Validators were slashed"))
    assert ids(store.search("slashed", None)) == ["a"]
    assert [a.id for a in store.without_embedding()] == ["a"]


@pytest.mark.parametrize("query", ['"', "AND OR NOT", "title:*", "NEAR(", "", "  ", "btc'; --"])
def test_search_accepts_any_text(store: Store, make_article: MakeArticle, query: str) -> None:
    store.add([make_article("a", "BTC and more")])
    store.search(query, None)


def test_processes_that_start_together_migrate_once(database_url: str) -> None:
    with ThreadPoolExecutor(4) as pool:
        applied = list(pool.map(lambda _: Store(database_url).migrate(), range(4)))
    assert sorted(len(names) for names in applied) == [0, 0, 0, 2]


def test_overview_counts_every_match(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a"), make_article("b", source="Decrypt"), make_article("c")])
    store.save_analysis("a", analysis(sentiment="bullish", coins=["BTC", "ETH"]))
    store.save_analysis("b", analysis(sentiment="bearish", coins=["BTC"]))
    overview = store.overview()
    assert (overview.articles, overview.sources) == (3, ["CoinDesk", "Decrypt"])
    assert [tuple(c.model_dump().values()) for c in overview.coins] == [
        ("BTC", 1, 0, 1),
        ("ETH", 1, 0, 0),
    ]
    assert store.overview(Filters(source="nobody")) == Overview(articles=0, sources=[], coins=[])


def test_the_daily_question_limit_holds_under_load(store: Store) -> None:
    with ThreadPoolExecutor(5) as pool:
        allowed = list(pool.map(lambda _: store.take_question(3), range(10)))
    assert sum(allowed) == 3


def test_search_finds_related_meaning_without_shared_words(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("btc", "Bitcoin rallies"), make_article("eth", "Ethereum upgrade")])
    embed_all(store)
    results = SearchEngine(store, TopicEmbedder()).search("satoshi")
    assert results[0].id == "btc"


def test_search_finds_nothing_for_an_unrelated_query(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("btc", "Bitcoin rallies"), make_article("eth", "Ethereum upgrade")])
    embed_all(store)
    engine = SearchEngine(store, TopicEmbedder())
    assert engine.search("stolen") == []
    assert ids(engine.search("vitalik")) == ["eth"]


def test_similar_articles_of_two_days_form_one_story(
    store: Store, make_article: MakeArticle
) -> None:
    store.add(
        [
            make_article("first", "Bitcoin rallies", age_hours=30, source="Decrypt"),
            make_article("second", "Bitcoin rises"),
            make_article("other", "Ethereum upgrade"),
            make_article("long-ago", "Bitcoin rallied", age_hours=100),
        ]
    )
    embed_all(store)
    store.assign_stories()
    stories = [
        sorted([story.article.id, *ids(story.others)]) for story in group_stories(store.articles())
    ]
    assert sorted(stories) == [["first", "second"], ["long-ago"], ["other"]]


def test_trend_counts_sentiments_per_day(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", age_hours=48), make_article("b"), make_article("unanalysed")])
    store.save_analysis("a", analysis(sentiment="bearish", coins=["BTC"]))
    store.save_analysis("b", analysis(sentiment="bullish", coins=["ETH"]))
    assert [(d.bullish, d.bearish) for d in store.trend()] == [(0, 1), (1, 0)]
    assert [(d.bullish, d.bearish) for d in store.trend(Filters(coin="ETH"))] == [(1, 0)]


def test_search_prefers_the_newer_of_two_equal_matches(
    store: Store, make_article: MakeArticle
) -> None:
    store.add(
        [make_article("old", "Solana outage", age_hours=240), make_article("new", "Solana outage")]
    )
    assert [a.id for a in SearchEngine(store, None).search("solana")] == ["new", "old"]


def test_filters_apply_before_the_candidate_limit(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article(f"n{i}", "Bitcoin bitcoin bitcoin") for i in range(80)])
    store.add([make_article("wanted", "A long story that mentions bitcoin", source="Decrypt")])
    results = SearchEngine(store, None).search("bitcoin", Filters(source="Decrypt"))
    assert [a.id for a in results] == ["wanted"]


def test_search_falls_back_to_keywords_when_the_model_cannot_load(
    store: Store, make_article: MakeArticle
) -> None:
    class BrokenEmbedder:
        def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
            raise OSError("download blocked")

    store.add([make_article("a", "Bitcoin rallies")])
    embed_all(store)
    assert [a.id for a in SearchEngine(store, BrokenEmbedder()).search("bitcoin")] == ["a"]


def test_coin_names_become_tickers() -> None:
    names = ["Bitcoin", "$btc", "Ether", "Shiba Inu", "PEPE", "not a coin", "ETHEREUM"]
    assert analysis(coins=names).coins == ["BTC", "ETH", "SHIB", "PEPE"]


def test_a_long_summary_ends_after_a_whole_sentence() -> None:
    assert analysis(summary=" Short. ").summary == "Short."
    sentences = analysis(summary="Bitcoin rose 2.4 percent today. " * 40).summary
    assert len(sentences) <= 600
    assert sentences.endswith("percent today.")
    assert analysis(summary="word " * 200).summary.endswith("word…")
