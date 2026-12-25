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
from crypto_news.store import Store

models.ALLOW_MODEL_REQUESTS = False

MakeArticle = Callable[..., FetchedArticle]


def binance(prices: Mapping[str, Sequence[float]], *, age_hours: float = 0) -> httpx.MockTransport:
    """Answers like Binance for these coins, with 30 minutes between their prices."""

    def respond(request: httpx.Request) -> httpx.Response:
        values = prices.get(request.url.params["symbol"].removesuffix("USDT"))
        if not values:
            return httpx.Response(400, json={"code": -1121, "msg": "Invalid symbol."})
        end = (datetime.now(UTC) - timedelta(hours=age_hours)).timestamp() * 1000
        opened = [*values[:1], *values]  # Each candle opens where the one before closed.
        start = end - 1_800_000 * (len(values) - 1)
        candles = [
            [int(start) + 1_800_000 * i, str(opened[i]), "", "", str(close)]
            for i, close in enumerate(values)
        ]
        return httpx.Response(200, json=candles)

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
