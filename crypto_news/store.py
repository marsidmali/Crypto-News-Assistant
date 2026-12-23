"""SQLite storage: articles, their full-text index and embeddings, and the last run's report.

One file holds everything, so the scheduled job can publish it and the web app can download it.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from crypto_news.models import Article, ArticleAnalysis, RunReport, Sentiment

# Raise this when the tables or the embedding model change. Old files are then refused, and since
# they only hold a few weeks of news, deleting them is the upgrade path.
SCHEMA_VERSION = 1

# Safe to run from several processes at once, as when all containers start on an empty volume.
_SCHEMA = f"""
BEGIN EXCLUSIVE;
CREATE TABLE IF NOT EXISTS articles (
    rowid INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    published_at INTEGER NOT NULL,
    excerpt TEXT NOT NULL,
    summary TEXT,
    sentiment TEXT,
    coins TEXT NOT NULL DEFAULT '[]',
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS articles_published_at ON articles (published_at);

CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5 (
    title, excerpt, summary, coins,
    content = 'articles', content_rowid = 'rowid', tokenize = 'porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS articles_insert AFTER INSERT ON articles BEGIN
    INSERT INTO articles_fts (rowid, title, excerpt, summary, coins)
    VALUES (new.rowid, new.title, new.excerpt, new.summary, new.coins);
END;
CREATE TRIGGER IF NOT EXISTS articles_delete AFTER DELETE ON articles BEGIN
    INSERT INTO articles_fts (articles_fts, rowid, title, excerpt, summary, coins)
    VALUES ('delete', old.rowid, old.title, old.excerpt, old.summary, old.coins);
END;
CREATE TRIGGER IF NOT EXISTS articles_update
AFTER UPDATE OF title, excerpt, summary, coins ON articles BEGIN
    INSERT INTO articles_fts (articles_fts, rowid, title, excerpt, summary, coins)
    VALUES ('delete', old.rowid, old.title, old.excerpt, old.summary, old.coins);
    INSERT INTO articles_fts (rowid, title, excerpt, summary, coins)
    VALUES (new.rowid, new.title, new.excerpt, new.summary, new.coins);
END;

CREATE TABLE IF NOT EXISTS last_run (
    id INTEGER PRIMARY KEY CHECK (id = 1), report TEXT NOT NULL
);
PRAGMA user_version = {SCHEMA_VERSION};
COMMIT;
"""  # noqa: S608

_COLUMNS = "id, url, title, source, published_at, excerpt, summary, sentiment, coins"


class SchemaMismatchError(RuntimeError):
    """The database file was written by an incompatible version of this project."""


def _to_article(row: sqlite3.Row) -> Article:
    values = {column: row[column] for column in _COLUMNS.split(", ")}
    values["published_at"] = datetime.fromtimestamp(row["published_at"], UTC)
    values["coins"] = json.loads(row["coins"])
    return Article(**values)


def schema_version(path: Path) -> int:
    """Read a file's schema version. 0 means empty; raises DatabaseError if it is not SQLite."""
    with closing(sqlite3.connect(path)) as connection:
        return int(connection.execute("PRAGMA user_version").fetchone()[0])


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        version = schema_version(path)
        if version == 0:
            with closing(sqlite3.connect(path, timeout=15)) as connection:
                connection.executescript(_SCHEMA)
        elif version != SCHEMA_VERSION:
            raise SchemaMismatchError(
                f"{path} has schema version {version}, expected {SCHEMA_VERSION}. "
                "Delete it to start with an empty database."
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # A connection per operation: safe across threads, and it never keeps the file open,
        # which would stop a newer snapshot from replacing it on Windows.
        with closing(sqlite3.connect(self.path, timeout=15)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def add(self, articles: Iterable[Article]) -> int:
        """Insert articles that are not stored yet and return how many were new."""
        rows = [
            (a.id, a.url, a.title, a.source, int(a.published_at.timestamp()), a.excerpt)
            for a in articles
        ]
        with self._connect() as connection:
            before = connection.execute("SELECT count(*) FROM articles").fetchone()[0]
            connection.executemany(
                "INSERT OR IGNORE INTO articles (id, url, title, source, published_at, excerpt) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            after = connection.execute("SELECT count(*) FROM articles").fetchone()[0]
        return int(after - before)

    def analysed_ids(self) -> set[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT id FROM articles WHERE summary IS NOT NULL")
            return {row["id"] for row in rows}

    def save_analysis(self, article_id: str, analysis: ArticleAnalysis) -> None:
        """Store an analysis. Clears the embedding, which was made from the older text."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE articles SET summary = ?, sentiment = ?, coins = ?, embedding = NULL "
                "WHERE id = ?",
                (analysis.summary, analysis.sentiment, json.dumps(analysis.coins), article_id),
            )

    def without_embedding(self) -> list[Article]:
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_COLUMNS} FROM articles WHERE embedding IS NULL"  # noqa: S608
            )
            return [_to_article(row) for row in rows]

    def save_embeddings(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        with self._connect() as connection:
            connection.executemany(
                "UPDATE articles SET embedding = ? WHERE id = ?",
                [(v.astype(np.float32).tobytes(), i) for i, v in zip(ids, vectors, strict=True)],
            )

    def embeddings(self) -> tuple[list[str], NDArray[np.float32]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, embedding FROM articles WHERE embedding IS NOT NULL"
            ).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        matrix = np.frombuffer(b"".join(row["embedding"] for row in rows), dtype=np.float32)
        return [row["id"] for row in rows], matrix.reshape(len(rows), -1)

    def keyword_ids(self, query: str) -> list[str]:
        """Ids of the articles matching any word of the query, best match first (BM25)."""
        words = "".join(c if c.isalnum() else " " for c in query).split()
        if not words:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT a.id FROM articles_fts JOIN articles a ON a.rowid = articles_fts.rowid "
                "WHERE articles_fts MATCH ? ORDER BY bm25(articles_fts, 3, 1, 1, 2)",
                (" OR ".join(f'"{word}"' for word in words),),
            )
            return [row["id"] for row in rows]

    def articles(
        self,
        *,
        since: datetime | None = None,
        source: str | None = None,
        sentiment: Sentiment | None = None,
        coin: str | None = None,
        limit: int | None = None,
    ) -> list[Article]:
        """Articles matching every given filter, newest first."""
        conditions = {
            "published_at >= ?": int(since.timestamp()) if since else None,
            "source = ?": source,
            "sentiment = ?": sentiment,
            "EXISTS (SELECT 1 FROM json_each(coins) WHERE value = ?)": coin and coin.upper(),
        }
        active = {sql: value for sql, value in conditions.items() if value is not None}
        where = f"WHERE {' AND '.join(active)}" if active else ""
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_COLUMNS} FROM articles {where} "  # noqa: S608
                "ORDER BY published_at DESC, id LIMIT ?",
                (*active.values(), -1 if limit is None else limit),
            )
            return [_to_article(row) for row in rows]

    def prune(self, retention_days: int) -> int:
        cutoff = datetime.now(UTC) - timedelta(days=retention_days)
        with self._connect() as connection:
            return connection.execute(
                "DELETE FROM articles WHERE published_at < ?", (int(cutoff.timestamp()),)
            ).rowcount

    def save_run(self, report: RunReport) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO last_run (id, report) VALUES (1, ?)",
                (report.model_dump_json(),),
            )

    def last_run(self) -> RunReport | None:
        with self._connect() as connection:
            row = connection.execute("SELECT report FROM last_run").fetchone()
        return RunReport.model_validate_json(row["report"]) if row else None
