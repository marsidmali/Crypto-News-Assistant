"""What the API and the command line share: the news, the assistant and the question limits."""

import asyncio
from uuid import UUID, uuid4

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessagesTypeAdapter

from crypto_news.assistant import Answer, AssistantError, Conversation, ask
from crypto_news.config import Settings
from crypto_news.models import Article
from crypto_news.search import LocalEmbedder, SearchEngine
from crypto_news.store import Store, StoredConversation

_ARTICLES = TypeAdapter(list[Article])


class QuestionLimitError(AssistantError):
    """No more questions are allowed, today or in this conversation."""


class NewsService:
    def __init__(self, settings: Settings, store: Store) -> None:
        self.settings = settings
        self.store = store
        self.engine = SearchEngine(store, LocalEmbedder() if settings.embeddings_enabled else None)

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

        answer = await ask(question, self.engine, settings.llm_model, conversation)
        # An unknown id is replaced, so that nobody can choose the id of a conversation.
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
