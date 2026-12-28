"""The chat with the assistant."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import streamlit as st

from crypto_news.api.app import ChatAnswer
from crypto_news.api.assistant import MAX_QUESTION_LENGTH, Answer
from crypto_news.web.client import ApiClient, ApiError
from crypto_news.web.formatting import age, plain

CHAT_HEIGHT = 380
USER_ICON, ASSISTANT_ICON = ":material/person:", ":material/auto_awesome:"
EXAMPLES = (
    "What were the biggest stories today?",
    "Why did Bitcoin's price move today?",
    "Were there any hacks or exploits this week?",
)


def show_answer(answer: Answer) -> None:
    text = answer.text.replace("$", r"\$")  # "$" starts a formula in Streamlit.
    for source in answer.sources:
        text = text.replace(f"[{source.number}]", rf"[\[{source.number}\]](<{source.url}>)")
    st.markdown(text)
    if answer.sources:
        with st.expander(f"Sources ({len(answer.sources)})"):
            for source in answer.sources:
                st.markdown(
                    f"{source.number}\\. [{plain(source.title)}](<{source.url}>), "
                    f"{plain(source.source)}, {age(source.published_at)}"
                )
    if answer.uses_prices:
        st.caption("Live prices from Binance.")
    elif not answer.sources:
        st.caption("This answer names no sources, so check it before you rely on it.")


@dataclass
class Exchange:
    """A question, and its answer or what went wrong once that is known."""

    question: str
    answer: Future[ChatAnswer]
    asked_at: float = field(default_factory=time.monotonic)


def _ask(client: ApiClient, widget: str) -> None:
    question, chat = st.session_state[widget], st.session_state["chat-history"]
    answered = [e.answer.result() for e in chat if e.answer.done() and not e.answer.exception()]
    conversation_id = answered[-1].conversation_id if answered else None
    # In the background, so that the page keeps reacting.
    thread = ThreadPoolExecutor(1)
    chat.append(Exchange(question, thread.submit(client.ask, question, conversation_id)))
    thread.shutdown(wait=False)


def _start_new_chat() -> None:
    st.session_state["chat-history"] = []


@st.fragment
def show_chat(client: ApiClient, enabled: bool) -> None:
    chat: list[Exchange] = st.session_state.setdefault("chat-history", [])
    with st.container(border=True, key="chat", height="stretch"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            st.subheader("Ask the assistant", width="content")
            if chat:
                st.button(
                    "New chat",
                    icon=":material/edit_square:",
                    type="tertiary",
                    key="new-chat",
                    on_click=_start_new_chat,
                )
        with st.container(height=CHAT_HEIGHT if chat else "stretch", border=False, key="messages"):
            for exchange in chat:
                st.chat_message("user", avatar=USER_ICON).markdown(plain(exchange.question))
                with st.chat_message("assistant", avatar=ASSISTANT_ICON):
                    show_exchange(exchange)
            if not chat:
                st.pills(
                    "Try one of these",
                    EXAMPLES,
                    key="example",
                    disabled=not enabled,
                    on_change=_ask,
                    args=(client, "example"),
                )
        st.chat_input(
            "Ask about crypto news" if enabled else "Needs a language model, see the README",
            key="question",
            max_chars=MAX_QUESTION_LENGTH,
            disabled=not enabled or any(not exchange.answer.done() for exchange in chat),
            on_submit=_ask,
            args=(client, "question"),
        )
        st.caption(
            "Answers use the articles and live prices, and can be wrong. Not financial advice."
        )


def show_exchange(exchange: Exchange) -> None:
    if not exchange.answer.done():
        show_progress(exchange)
        return
    try:
        show_answer(exchange.answer.result())
    except ApiError as error:
        st.error(str(error))


@st.fragment(run_every=1)
def show_progress(exchange: Exchange) -> None:
    if exchange.answer.done():
        st.rerun()
    st.caption(f"Reading the news… {time.monotonic() - exchange.asked_at:.0f} s")
