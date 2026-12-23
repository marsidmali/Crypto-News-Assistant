"""What the web app and the API share: the data, the search engine and the question budget."""

import asyncio
from collections.abc import Callable
from datetime import UTC, date, datetime
from threading import Lock

from crypto_news.assistant import Answer, AssistantError, Conversation, ask
from crypto_news.config import Settings
from crypto_news.search import LocalEmbedder, SearchEngine
from crypto_news.snapshot import SnapshotSync
from crypto_news.store import Store


class QuestionLimitError(AssistantError):
    """The day's question budget is used up."""


def _today() -> date:
    return datetime.now(UTC).date()


class DailyQuota:
    """Caps what a public site can spend on the LLM per day. The count restarts with the app."""

    def __init__(self, limit: int, today: Callable[[], date] = _today) -> None:
        self._limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = Lock()

    def take(self) -> bool:
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self._limit:
                return False
            self._used += 1
            return True


class NewsService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._snapshot = (
            SnapshotSync(
                settings.snapshot_url, settings.database_path, settings.snapshot_refresh_seconds
            )
            if settings.snapshot_url
            else None
        )
        self.refresh()
        self.store = Store(settings.database_path)
        self.engine = SearchEngine(
            self.store, LocalEmbedder() if settings.embeddings_enabled else None
        )
        self._quota = DailyQuota(settings.questions_per_day)

    def refresh(self) -> None:
        """Get the latest published news, when this app runs on a snapshot."""
        if self._snapshot:
            self._snapshot.refresh()

    async def ask(self, question: str, conversation: Conversation) -> Answer:
        if not self.settings.llm_model:
            raise AssistantError("Questions are turned off: no language model is configured.")
        if not self._quota.take():
            raise QuestionLimitError("Today's question limit is reached. Come back tomorrow.")
        await asyncio.to_thread(self.refresh)
        return await ask(question, self.engine, self.settings.llm_model, conversation)
