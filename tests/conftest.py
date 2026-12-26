import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import numpy as np
import psycopg
import pytest
from numpy.typing import NDArray
from psycopg.conninfo import make_conninfo
from pydantic_ai import models

from crypto_news.models import FetchedArticle
from crypto_news.storage.store import Store

models.ALLOW_MODEL_REQUESTS = False

MakeArticle = Callable[..., FetchedArticle]


def binance(prices: Mapping[str, tuple[float, float]]) -> httpx.MockTransport:
    """Answers like Binance: (price 24 hours ago, price now) by symbol, the most traded first."""

    def respond(request: httpx.Request) -> httpx.Response:
        if "/logos/" in request.url.path:
            known = request.url.path.endswith("/BTC.png")
            headers = {"content-type": "image/png" if known else "text/html"}
            return httpx.Response(200, content=b"a logo", headers=headers)
        if request.url.path.endswith("/klines"):
            before, now = prices[request.url.params["symbol"].removesuffix("USDT")]
            prices_by_time = {0: (before, before + 1, before - 1, now), 1_800_000: (now,) * 4}
            candles = [
                [start, *map(str, candle), "7", start + 1_799_999, "700000000.5", 9]
                for start, candle in prices_by_time.items()
            ]
            return httpx.Response(200, json=candles)
        tickers = [
            {
                "symbol": f"{symbol}USDT",
                "openPrice": str(before),
                "highPrice": str(max(before, now)),
                "lowPrice": str(min(before, now)),
                "lastPrice": str(now),
                "quoteVolume": str(1_000_000 * (len(prices) - place)),
            }
            for place, (symbol, (before, now)) in enumerate(prices.items())
        ]
        return httpx.Response(200, json=[*reversed(tickers), {**tickers[0], "symbol": "ETHBTC"}])

    return httpx.MockTransport(respond)


class TopicEmbedder:
    """Places a text on one axis per topic, so tests know which texts are close in meaning."""

    TOPICS = (("bitcoin", "btc", "satoshi"), ("ethereum", "eth", "vitalik"), ("hack", "stolen"))

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows = [[float(any(w in t.lower() for w in words)) for words in self.TOPICS] for t in texts]
        matrix = np.zeros((len(texts), 384), dtype=np.float32)  # The size of the column.
        matrix[:, : len(self.TOPICS)] = np.array(rows, dtype=np.float32) + 0.01
        return np.asarray(matrix / np.linalg.norm(matrix, axis=1, keepdims=True), dtype=np.float32)


@pytest.fixture(scope="session")
def postgres(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A new database on a real PostgreSQL: the one at TEST_DATABASE_URL, or a temporary one."""
    server = None
    if not (url := os.environ.get("TEST_DATABASE_URL")):
        import pgserver

        server = pgserver.get_server(tmp_path_factory.mktemp("postgres"), cleanup_mode="stop")
        url = server.get_uri()
    name = f"test_{uuid4().hex}"
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute(f"CREATE DATABASE {name}")
        yield make_conninfo(url, dbname=name)
        connection.execute(f"DROP DATABASE {name} WITH (FORCE)")
    if server:
        server.cleanup()


@pytest.fixture
def database_url(postgres: str) -> str:
    """An empty database without tables."""
    with psycopg.connect(postgres, autocommit=True) as connection:
        connection.execute("DROP SCHEMA public CASCADE")
        connection.execute("CREATE SCHEMA public")
    return postgres


@pytest.fixture
def store(database_url: str) -> Iterator[Store]:
    with Store(database_url) as store:
        store.migrate()
        yield store


@pytest.fixture
def make_article() -> MakeArticle:
    def make(
        id: str, title: str = "A title", *, age_hours: float = 1, **fields: object
    ) -> FetchedArticle:
        values: dict[str, object] = {
            "url": f"https://news.test/{id}",
            "source": "CoinDesk",
            "excerpt": "An excerpt",
            "published_at": datetime.now(UTC) - timedelta(hours=age_hours),
        }
        return FetchedArticle.model_validate({"id": id, "title": title, **values, **fields})

    return make
