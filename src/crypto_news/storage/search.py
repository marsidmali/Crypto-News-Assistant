"""Turns texts into embeddings, and searches the store by keyword and meaning together."""

import logging
from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from crypto_news.models import Article
from crypto_news.storage.store import Filters, Store

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

# Changing this needs a migration that recreates the embedding column.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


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

    def prepare(self) -> None:
        """Load the embedding model now, so that the first search does not wait for it."""
        self._embed("ready")

    def _embed(self, query: str) -> NDArray[np.float32] | None:
        if self._embedder is None:
            return None
        try:
            vector: NDArray[np.float32] = self._embedder.embed([query])[0]
        except Exception:
            logger.exception("Embedding model unavailable, using keyword search only")
            self._embedder = None
            return None
        return vector

    def search(
        self, query: str, filters: Filters | None = None, *, limit: int = 8
    ) -> list[Article]:
        return self.store.search(query, self._embed(query), filters, limit=limit)
