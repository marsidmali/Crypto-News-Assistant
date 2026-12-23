"""Hybrid search: keyword (BM25) and meaning (embeddings) rankings, fused and weighted by age."""

import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from crypto_news.models import Article, Sentiment
from crypto_news.store import Store

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CANDIDATES = 50
# The usual constant for reciprocal rank fusion; it stops the first ranks from dominating.
RRF_K = 60
# News loses half its weight every week, so a fresh story beats an equally relevant old one.
HALF_LIFE_DAYS = 7


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


class LocalEmbedder:
    """Runs a small embedding model on the CPU. Downloads it (about 70 MB) on first use."""

    @cached_property
    def _model(self) -> "TextEmbedding":
        from fastembed import TextEmbedding

        return TextEmbedding(EMBEDDING_MODEL)

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.array(list(self._model.embed(list(texts))), dtype=np.float32)


def embedding_text(article: Article) -> str:
    return f"{article.title}\n{article.text}"


class SearchEngine:
    def __init__(self, store: Store, embedder: Embedder | None) -> None:
        self.store = store
        self._embedder = embedder

    def _semantic_ids(self, query: str) -> list[str]:
        if self._embedder is None:
            return []
        ids, matrix = self.store.embeddings()
        if not ids:
            return []
        try:
            vector = self._embedder.embed([query])[0]
        except Exception:
            # The model is an optional download. Without it, keyword search still works.
            logger.exception("Embedding model unavailable, using keyword search only")
            self._embedder = None
            return []
        # The vectors have unit length, so the dot product is the cosine similarity.
        return [ids[i] for i in np.argsort(matrix @ vector)[::-1]]

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        since: datetime | None = None,
        source: str | None = None,
        sentiment: Sentiment | None = None,
        coin: str | None = None,
    ) -> list[Article]:
        allowed = {
            article.id: article
            for article in self.store.articles(
                since=since, source=source, sentiment=sentiment, coin=coin
            )
        }
        scores: dict[str, float] = defaultdict(float)
        for ranking in (self.store.keyword_ids(query), self._semantic_ids(query)):
            matching = [article_id for article_id in ranking if article_id in allowed]
            for rank, article_id in enumerate(matching[:CANDIDATES]):
                scores[article_id] += 1 / (RRF_K + rank)

        now = datetime.now(UTC)

        def weighted(article: Article) -> float:
            age_days = (now - article.published_at).total_seconds() / 86400
            return float(scores[article.id] * 0.5 ** (age_days / HALF_LIFE_DAYS))

        found = (allowed[article_id] for article_id in scores)
        return sorted(found, key=weighted, reverse=True)[:limit]
