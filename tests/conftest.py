from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic_ai import models

from crypto_news.models import FetchedArticle
from crypto_news.store import Store

# No test may reach a real, billed model.
models.ALLOW_MODEL_REQUESTS = False

MakeArticle = Callable[..., FetchedArticle]


class TopicEmbedder:
    """Places a text on one axis per topic, so tests know which texts are close in meaning."""

    TOPICS = (("bitcoin", "btc", "satoshi"), ("ethereum", "eth", "vitalik"), ("hack", "stolen"))

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        rows = [[float(any(w in t.lower() for w in words)) for words in self.TOPICS] for t in texts]
        matrix = np.array(rows, dtype=np.float32) + 0.01
        return np.asarray(matrix / np.linalg.norm(matrix, axis=1, keepdims=True), dtype=np.float32)


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "news.db")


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
