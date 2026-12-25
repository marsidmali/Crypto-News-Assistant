"""PostgreSQL storage: articles with their search indexes, run reports, chats and the quota."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from importlib.resources import files
from typing import Any, LiteralString, cast
from uuid import UUID

import numpy as np
import psycopg
from numpy.typing import NDArray
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from crypto_news.models import Article, ArticleAnalysis, Briefing, Coin, RunReport, Sentiment

_COLUMNS: LiteralString = (
    "id, url, title, source, published_at, excerpt, summary, sentiment, coins, story_id"
)
# An arbitrary constant that serialises concurrent migrations.
_MIGRATION_LOCK = 7_203_115
CONVERSATION_LIFETIME = timedelta(days=1)

# Cosine similarities, measured on a day of real news. A match in meaning must stand out from the
# typical article, because every query is somewhat similar to every article.
_MIN_SIMILARITY = 0.53
_MIN_ABOVE_TYPICAL = 0.11
_MAX_BELOW_BEST = 0.08
_SAME_STORY = 0.87
_STORY_WINDOW = timedelta(hours=48)

_CANDIDATES = 50
# Reciprocal rank fusion.
_RRF_K = 60
# An article's score halves every week.
_HALF_LIFE_DAYS = 7

_SEARCH: LiteralString = """
WITH filtered AS MATERIALIZED (
    SELECT * FROM articles WHERE {conditions}
),
by_all_words AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(search, query) DESC, id) AS position
    FROM filtered, plainto_tsquery('english', %(words)s) AS query
    WHERE search @@ query
    ORDER BY position LIMIT %(candidates)s
),
similarities AS (
    SELECT id, 1 - (embedding <=> %(vector)s::vector) AS similarity
    FROM articles
    WHERE embedding IS NOT NULL AND %(vector)s::text IS NOT NULL
),
by_meaning AS (
    SELECT id, row_number() OVER (ORDER BY similarity DESC, id) AS position
    FROM filtered JOIN similarities USING (id)
    WHERE similarity >= greatest(
        %(min_similarity)s,
        (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY similarity) FROM similarities)
            + %(min_above_typical)s,
        (SELECT max(similarity) FROM filtered JOIN similarities USING (id)) - %(max_below_best)s
    )
    ORDER BY position LIMIT %(candidates)s
),
by_any_word AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(search, query) DESC, id) AS position
    FROM filtered, websearch_to_tsquery('english', %(any_word)s) AS query
    WHERE search @@ query
        AND NOT EXISTS (SELECT 1 FROM by_all_words) AND NOT EXISTS (SELECT 1 FROM by_meaning)
    ORDER BY position LIMIT %(candidates)s
),
scored AS (
    SELECT id, sum(1.0 / (%(k)s + position)) AS score
    FROM (
        SELECT * FROM by_all_words
        UNION ALL SELECT * FROM by_meaning
        UNION ALL SELECT * FROM by_any_word
    ) AS matches
    GROUP BY id
)
SELECT {columns} FROM filtered JOIN scored USING (id)
ORDER BY score * 0.5 ^ (
    extract(epoch FROM now() - published_at)::float8 / 86400 / %(half_life)s
) DESC
LIMIT %(limit)s
"""


class CoinSentiment(BaseModel):
    coin: str
    bullish: int
    neutral: int
    bearish: int


class DaySentiment(BaseModel):
    day: date
    bullish: int
    neutral: int
    bearish: int


class Overview(BaseModel):
    """Counts over every article that matches the filters, however many are listed."""

    articles: int
    sources: list[str]
    coins: list[CoinSentiment]


@dataclass(frozen=True)
class Filters:
    since: datetime | None = None
    source: str | None = None
    sentiment: Sentiment | None = None
    coin: str | None = None

    def sql(self) -> tuple[LiteralString, dict[str, Any]]:
        conditions: list[LiteralString] = ["true"]
        values: dict[str, Any] = {}
        if self.since:
            conditions.append("published_at >= %(since)s")
            values["since"] = self.since
        if self.source:
            conditions.append("source = %(source)s")
            values["source"] = self.source
        if self.sentiment:
            conditions.append("sentiment = %(sentiment)s")
            values["sentiment"] = self.sentiment
        if self.coin:
            conditions.append("coins @> ARRAY[%(coin)s]::text[]")
            values["coin"] = self.coin.upper()
        return " AND ".join(conditions), values


@dataclass(frozen=True)
class StoredConversation:
    questions: int
    messages: str
    articles: str


def _vector(values: NDArray[np.float32]) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


class Store:
    def __init__(self, url: str) -> None:
        self._url = url
        # Suits serverless databases, which suspend when idle and drop open connections.
        self._pool = ConnectionPool(
            url,
            min_size=0,
            max_size=5,
            max_idle=60,
            check=ConnectionPool.check_connection,
            kwargs={"row_factory": dict_row, "prepare_threshold": None},
            open=False,
        )

    def open(self) -> "Store":
        self._pool.open()
        return self

    def close(self) -> None:
        self._pool.close()

    def __enter__(self) -> "Store":
        return self.open()

    def __exit__(self, *_: object) -> None:
        self.close()

    def _rows(self, query: LiteralString, values: Any = None) -> list[dict[str, Any]]:
        with self._pool.connection() as connection:
            cursor = connection.execute(query, values)
            return cast(list[dict[str, Any]], cursor.fetchall() if cursor.description else [])

    def migrate(self) -> list[str]:
        """Apply the migrations that this database does not have yet, and return their names."""
        applied = []
        folder = files("crypto_news") / "migrations"
        with psycopg.connect(self._url) as connection:
            connection.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            known = {row[0] for row in connection.execute("SELECT name FROM schema_migrations")}
            for file in sorted(folder.iterdir(), key=lambda file: file.name):
                if file.name.endswith(".sql") and file.name not in known:
                    connection.execute(file.read_bytes())
                    connection.execute(
                        "INSERT INTO schema_migrations (name) VALUES (%s)", (file.name,)
                    )
                    applied.append(file.name)
        return applied

    def add(self, articles: Iterable[Article]) -> int:
        """Insert articles that are not stored yet and return how many were new."""
        rows = [(a.id, a.url, a.title, a.source, a.published_at, a.excerpt) for a in articles]
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO articles (id, url, title, source, published_at, excerpt) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
                rows,
            )
            return max(cursor.rowcount, 0)

    def analysed_ids(self) -> set[str]:
        rows = self._rows("SELECT id FROM articles WHERE summary IS NOT NULL")
        return {row["id"] for row in rows}

    def save_analysis(self, article_id: str, analysis: ArticleAnalysis) -> None:
        """Store an analysis. Clears the embedding, which was made from the older text."""
        self._rows(
            "UPDATE articles SET summary = %s, sentiment = %s, coins = %s, embedding = NULL "
            "WHERE id = %s",
            (analysis.summary, analysis.sentiment, analysis.coins, article_id),
        )

    def without_embedding(self) -> list[Article]:
        rows = self._rows("SELECT " + _COLUMNS + " FROM articles WHERE embedding IS NULL")
        return [Article(**row) for row in rows]

    def save_embeddings(self, ids: Sequence[str], vectors: NDArray[np.float32]) -> None:
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.executemany(
                "UPDATE articles SET embedding = %s::vector WHERE id = %s",
                [(_vector(v), i) for i, v in zip(ids, vectors, strict=True)],
            )

    def assign_stories(self) -> None:
        """Give each new article the story of the most similar recent one, or a new story."""
        with self._pool.connection() as connection:
            new = connection.execute(
                "SELECT id FROM articles WHERE story_id IS NULL AND embedding IS NOT NULL "
                "ORDER BY published_at, id"
            ).fetchall()
            for row in cast(list[dict[str, Any]], new):
                connection.execute(
                    "UPDATE articles AS a SET story_id = coalesce(("
                    "  SELECT first.id FROM articles AS first "
                    "  WHERE first.id = first.story_id "
                    "  AND abs(extract(epoch FROM first.published_at - a.published_at)) <= %s "
                    "  AND 1 - (first.embedding <=> a.embedding) >= %s "
                    "  ORDER BY first.embedding <=> a.embedding LIMIT 1"
                    "), a.id) WHERE a.id = %s",
                    (_STORY_WINDOW.total_seconds(), _SAME_STORY, row["id"]),
                )

    def articles(self, filters: Filters | None = None, *, limit: int = 1000) -> list[Article]:
        """Articles matching every given filter, newest first."""
        conditions, values = (filters or Filters()).sql()
        rows = self._rows(
            "SELECT " + _COLUMNS + " FROM articles WHERE " + conditions + " "
            "ORDER BY published_at DESC, id LIMIT %(limit)s",
            {**values, "limit": limit},
        )
        return [Article(**row) for row in rows]

    def search(
        self,
        query: str,
        vector: NDArray[np.float32] | None,
        filters: Filters | None = None,
        *,
        limit: int = 8,
    ) -> list[Article]:
        """Fuse the best matches by keyword and by meaning, and favour recent articles."""
        conditions, values = (filters or Filters()).sql()
        words = "".join(c if c.isalnum() else " " for c in query).split()
        rows = self._rows(
            _SEARCH.format(conditions=conditions, columns=_COLUMNS),
            {
                **values,
                "words": " ".join(words),
                "any_word": " or ".join(words),
                "vector": None if vector is None else _vector(vector),
                "min_similarity": _MIN_SIMILARITY,
                "min_above_typical": _MIN_ABOVE_TYPICAL,
                "max_below_best": _MAX_BELOW_BEST,
                "candidates": _CANDIDATES,
                "k": _RRF_K - 1,  # Positions start at 1.
                "half_life": _HALF_LIFE_DAYS,
                "limit": limit,
            },
        )
        return [Article(**row) for row in rows]

    def overview(self, filters: Filters | None = None) -> Overview:
        conditions, values = (filters or Filters()).sql()
        totals = self._rows(
            "SELECT count(*) AS articles, "
            "coalesce(array_agg(DISTINCT source ORDER BY source), '{}') AS sources "
            "FROM articles WHERE " + conditions,
            values,
        )[0]
        coins = self._rows(
            "SELECT coin, count(*) FILTER (WHERE sentiment = 'bullish') AS bullish, "
            "count(*) FILTER (WHERE sentiment = 'neutral') AS neutral, "
            "count(*) FILTER (WHERE sentiment = 'bearish') AS bearish "
            "FROM articles, unnest(coins) AS coin WHERE " + conditions + " "
            "GROUP BY coin ORDER BY count(*) DESC, coin",
            values,
        )
        return Overview(**totals, coins=[CoinSentiment(**row) for row in coins])

    def trend(self, filters: Filters | None = None) -> list[DaySentiment]:
        """The number of articles of each sentiment per day, oldest first."""
        conditions, values = (filters or Filters()).sql()
        rows = self._rows(
            "SELECT (published_at AT TIME ZONE 'UTC')::date AS day, "
            "count(*) FILTER (WHERE sentiment = 'bullish') AS bullish, "
            "count(*) FILTER (WHERE sentiment = 'neutral') AS neutral, "
            "count(*) FILTER (WHERE sentiment = 'bearish') AS bearish "
            "FROM articles WHERE sentiment IS NOT NULL AND " + conditions + " "
            "GROUP BY day ORDER BY day",
            values,
        )
        return [DaySentiment(**row) for row in rows]

    def prune(self, retention_days: int) -> int:
        """Delete old articles, reports and chats, and return how many articles that were."""
        now = datetime.now(UTC)
        cutoff = now - timedelta(days=retention_days)
        self._rows("DELETE FROM runs WHERE finished_at < %s", (cutoff,))
        self._rows(
            "DELETE FROM conversations WHERE updated_at < %s", (now - CONVERSATION_LIFETIME,)
        )
        return len(
            self._rows("DELETE FROM articles WHERE published_at < %s RETURNING 1", (cutoff,))
        )

    def save_run(self, report: RunReport) -> None:
        self._rows(
            "INSERT INTO runs (finished_at, report) VALUES (%s, %s::jsonb)",
            (report.finished_at, report.model_dump_json()),
        )

    def last_run(self) -> RunReport | None:
        rows = self._rows("SELECT report FROM runs ORDER BY finished_at DESC LIMIT 1")
        return RunReport.model_validate(rows[0]["report"]) if rows else None

    def save_coins(self, coins: Sequence[Coin]) -> None:
        """Replace the list of coins, which is ordered by market capitalisation."""
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.execute("DELETE FROM coins")
            cursor.executemany(
                "INSERT INTO coins (symbol, name, icon, rank) VALUES (%s, %s, %s, %s)",
                [(c.symbol, c.name, c.icon, rank) for rank, c in enumerate(coins, start=1)],
            )

    def coins(self) -> list[Coin]:
        return [
            Coin(**row) for row in self._rows("SELECT symbol, name, icon FROM coins ORDER BY rank")
        ]

    def last_briefing(self, since: datetime) -> Briefing | None:
        rows = self._rows(
            "SELECT report->'briefing' AS briefing FROM runs "
            "WHERE jsonb_typeof(report->'briefing') = 'object' AND finished_at >= %s "
            "ORDER BY finished_at DESC LIMIT 1",
            (since,),
        )
        return Briefing.model_validate(rows[0]["briefing"]) if rows else None

    def take_question(self, day_limit: int) -> bool:
        """Count one question against today's limit. False if the limit is used up."""
        return bool(
            self._rows(
                "INSERT INTO daily_questions AS d (day, used) "
                "VALUES ((now() AT TIME ZONE 'UTC')::date, 1) "
                "ON CONFLICT (day) DO UPDATE SET used = d.used + 1 WHERE d.used < %s "
                "RETURNING used",
                (day_limit,),
            )
        )

    def conversation(self, id: UUID) -> StoredConversation | None:
        rows = self._rows(
            "SELECT questions, messages::text AS messages, articles::text AS articles "
            "FROM conversations WHERE id = %s",
            (id,),
        )
        return StoredConversation(**rows[0]) if rows else None

    def save_conversation(self, id: UUID, conversation: StoredConversation) -> None:
        self._rows(
            "INSERT INTO conversations (id, questions, messages, articles) "
            "VALUES (%s, %s, %s::jsonb, %s::jsonb) "
            "ON CONFLICT (id) DO UPDATE SET questions = excluded.questions, "
            "messages = excluded.messages, articles = excluded.articles, updated_at = now()",
            (id, conversation.questions, conversation.messages, conversation.articles),
        )
