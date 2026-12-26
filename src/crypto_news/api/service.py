"""What the API and the command line share: the news, the assistant and the question limits."""

import asyncio
import logging
from uuid import UUID, uuid4

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessagesTypeAdapter

from crypto_news.api.assistant import Answer, AssistantError, Conversation, ask
from crypto_news.api.market import Market
from crypto_news.config import Settings
from crypto_news.models import Article
from crypto_news.news.edition import refresh
from crypto_news.storage.search import LocalEmbedder, SearchEngine
from crypto_news.storage.store import Store, StoredConversation

logger = logging.getLogger(__name__)

_ARTICLES = TypeAdapter(list[Article])
REFRESH_SECONDS = 900


class QuestionLimitError(AssistantError):
    """No more questions are allowed, today or in this conversation."""


class NewsService:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self._embedder = LocalEmbedder() if settings.embeddings_enabled else None
        self.engine = SearchEngine(store, self._embedder)
        self.market = Market()

    async def keep_fresh(self) -> None:
        """Look for newer news now and every few minutes."""
        while True:
            try:
                # In a thread of its own, because embedding would block the event loop.
                await asyncio.to_thread(
                    lambda: asyncio.run(refresh(self.settings, self.store, self._embedder))
                )
            except Exception:
                logger.exception("Could not refresh the news")
            await asyncio.sleep(REFRESH_SECONDS)

    async def ask(self, question: str, conversation_id: UUID | None = None) -> tuple[UUID, Answer]:
        """Answer a question, continuing the conversation if one is given and still exists."""
        settings = self.settings
        if not settings.llm_model:
            raise AssistantError("Questions are turned off: no language model is configured.")

        stored = None
        if conversation_id:
            stored = await asyncio.to_thread(self.store.conversation, conversation_id)
        conversation, asked = Conversation(), 0
        if stored:
            asked = stored.questions
            conversation.messages = ModelMessagesTypeAdapter.validate_json(stored.messages)
            conversation.articles = _ARTICLES.validate_json(stored.articles)
        if asked >= settings.questions_per_conversation:
            raise QuestionLimitError("This conversation has reached its limit. Start a new one.")
        if not await asyncio.to_thread(self.store.take_question, settings.questions_per_day):
            raise QuestionLimitError("Today's question limit is reached. Come back tomorrow.")

        answer = await ask(question, self.engine, self.market, settings.llm_model, conversation)
        # Clients cannot choose the id of a new conversation.
        id_ = conversation_id if conversation_id and stored else uuid4()
        await asyncio.to_thread(
            self.store.save_conversation,
            id_,
            StoredConversation(
                questions=asked + 1,
                messages=ModelMessagesTypeAdapter.dump_json(conversation.messages).decode(),
                articles=_ARTICLES.dump_json(conversation.articles).decode(),
            ),
        )
        return id_, answer
