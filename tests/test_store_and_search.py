import sqlite3
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from conftest import MakeArticle, TopicEmbedder
from numpy.typing import NDArray

from crypto_news.models import ArticleAnalysis
from crypto_news.search import SearchEngine, embedding_text
from crypto_news.store import SchemaMismatchError, Store


def analysis(**fields: object) -> ArticleAnalysis:
    values = {"summary": "A summary", "sentiment": "neutral", "coins": [], **fields}
    return ArticleAnalysis.model_validate(values)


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


def test_the_full_article_text_is_never_written_to_the_file(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", body="the publishers copyrighted text")])
    assert b"copyrighted" not in store.path.read_bytes()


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

    found = store.articles(
        since=datetime.now(UTC) - timedelta(hours=24),
        source="CoinDesk",
        sentiment="bullish",
        coin="btc",
    )
    assert [a.id for a in found] == ["match"]
    assert found[0].coins == ["BTC"]


def test_prune_removes_old_articles_from_the_search_index_too(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("old", "Bitcoin", age_hours=24 * 15), make_article("new", "Bitcoin")])
    assert store.prune(retention_days=14) == 1
    assert store.keyword_ids("bitcoin") == ["new"]


def test_analysis_is_searchable_and_resets_the_embedding(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a")])
    embed_all(store)
    assert store.without_embedding() == []

    store.save_analysis("a", analysis(summary="Validators were slashed"))
    assert store.keyword_ids("slashed") == ["a"]
    assert [a.id for a in store.without_embedding()] == ["a"]


@pytest.mark.parametrize("query", ['"', "AND OR NOT", "title:*", "NEAR(", "", "  ", "btc'; --"])
def test_search_accepts_any_text(store: Store, make_article: MakeArticle, query: str) -> None:
    store.add([make_article("a", "BTC and more")])
    store.keyword_ids(query)


def test_several_processes_can_create_the_same_database(tmp_path: Path) -> None:
    path = tmp_path / "shared.db"
    with ThreadPoolExecutor(8) as pool:
        stores = list(pool.map(lambda _: Store(path), range(8)))
    assert all(s.articles() == [] for s in stores)


def test_an_incompatible_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "future.db"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version = 999")
    connection.close()
    with pytest.raises(SchemaMismatchError, match="999"):
        Store(path)


def test_search_finds_related_meaning_without_shared_words(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("btc", "Bitcoin rallies"), make_article("eth", "Ethereum upgrade")])
    embed_all(store)
    results = SearchEngine(store, TopicEmbedder()).search("satoshi")
    assert results[0].id == "btc"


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
    results = SearchEngine(store, None).search("bitcoin", source="Decrypt")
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
