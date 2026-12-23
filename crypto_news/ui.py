"""The web app's pages: the news with filters, and questions about the news."""

import asyncio
import re
from collections import Counter
from collections.abc import Coroutine
from datetime import UTC, datetime, timedelta
from threading import Thread
from typing import Any

import altair as alt
import streamlit as st

from crypto_news.assistant import MAX_QUESTION_LENGTH, Answer, AssistantError, Conversation
from crypto_news.config import bootstrap
from crypto_news.models import Article, Sentiment
from crypto_news.service import NewsService

PERIODS = {"24 hours": 1, "3 days": 3, "7 days": 7, "14 days": 14}
SENTIMENTS: dict[Sentiment, str] = {
    "bullish": ":blue-badge[▲ Bullish]",
    "neutral": ":gray-badge[● Neutral]",
    "bearish": ":red-badge[▼ Bearish]",
}
# (bullish, bearish) for each theme: opposite hues that colour-blind readers can tell apart.
CHART_COLORS = {"light": ("#257de0", "#ec4647"), "dark": ("#338ced", "#eb6263")}
CHART_COINS = 8
PAGE_SIZE = 25
ANSWER_TIMEOUT_SECONDS = 120
EXAMPLES = (
    "What were the biggest stories today?",
    "What is the latest on Bitcoin ETFs?",
    "Were there any hacks or exploits this week?",
)


@st.cache_resource(show_spinner="Loading the news…")
def get_service() -> NewsService:
    return NewsService(bootstrap())


@st.cache_resource
def _event_loop() -> asyncio.AbstractEventLoop:
    # Streamlit runs every interaction in a new thread. The LLM clients keep connections open
    # between calls, and those only work on the event loop that opened them, so all share one.
    loop = asyncio.new_event_loop()
    Thread(target=loop.run_forever, name="llm", daemon=True).start()
    return loop


def run_async(coroutine: Coroutine[Any, Any, Answer]) -> Answer:
    future = asyncio.run_coroutine_threadsafe(coroutine, _event_loop())
    try:
        return future.result(ANSWER_TIMEOUT_SECONDS)
    except TimeoutError:
        future.cancel()
        raise AssistantError("The answer took too long. Try a simpler question.") from None


def plain(text: str) -> str:
    """Escape text from the feeds, so that it cannot add links, images or formatting."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)


def age(moment: datetime) -> str:
    minutes = int((datetime.now(UTC) - moment).total_seconds() // 60)
    if minutes < 60:
        return f"{max(minutes, 0)} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // (24 * 60)} days ago"


def show_article(article: Article) -> None:
    with st.container(border=True):
        st.markdown(f"**[{plain(article.title)}](<{article.url}>)**")
        details = [f":gray[{plain(article.source)} · {age(article.published_at)}]"]
        if article.sentiment:
            details.append(SENTIMENTS[article.sentiment])
        if article.coins:
            details.append(f":gray[{plain(', '.join(article.coins))}]")
        st.markdown(" ".join(details))
        st.markdown(plain(article.text))


def show_sentiment_by_coin(articles: list[Article]) -> None:
    counts = Counter((coin, a.sentiment) for a in articles for coin in a.coins)
    leaning: Counter[str] = Counter()
    for (coin, sentiment), count in counts.items():
        if sentiment in ("bullish", "bearish"):
            leaning[coin] += count
    coins = [coin for coin, _ in leaning.most_common(CHART_COINS)]
    if not coins:
        return

    sides: dict[Sentiment, int] = {"bullish": 1, "bearish": -1}
    rows = [
        {"Coin": coin, "Sentiment": name.capitalize(), "Articles": count, "position": side * count}
        for coin in coins
        for name, side in sides.items()
        if (count := counts[coin, name])
    ]
    theme = "dark" if st.context.theme.type == "dark" else "light"
    base = alt.Chart(alt.InlineData(values=rows)).encode(
        x=alt.X("position:Q", axis=None),
        y=alt.Y("Coin:N", sort=coins, axis=alt.Axis(title=None, ticks=False, domain=False)),
        tooltip=["Coin:N", "Sentiment:N", "Articles:Q"],
    )
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Sentiment:N",
            scale=alt.Scale(domain=["Bearish", "Bullish"], range=CHART_COLORS[theme][::-1]),
            legend=alt.Legend(title=None, orient="top"),
        )
    )
    ink = "#9c9c9c" if theme == "dark" else "#666666"
    text = base.encode(text="Articles:Q")
    bullish = text.transform_filter("datum.position > 0").mark_text(align="left", dx=5, color=ink)
    bearish = text.transform_filter("datum.position < 0").mark_text(align="right", dx=-5, color=ink)
    st.subheader("Sentiment by coin")
    st.caption("Number of bearish (left) and bullish (right) articles in the selection below.")
    st.altair_chart(
        alt.layer(bars, bullish, bearish).properties(height=30 * len(coins) + 40), width="stretch"
    )
    with st.expander("View as a table"):
        st.dataframe(
            [
                {"Coin": coin, **{name.capitalize(): counts[coin, name] for name in SENTIMENTS}}
                for coin in coins
            ],
            hide_index=True,
        )


def show_last_run(service: NewsService) -> None:
    report = service.store.last_run()
    if not report:
        return
    failed = [feed for feed in report.feeds if feed.error]
    working = len(report.feeds) - len(failed)
    st.caption(f"Updated {age(report.finished_at)} from {working} of {len(report.feeds)} sources")
    if failed or report.analysis_error:
        with st.expander("Problems in the last update"):
            for feed in failed:
                st.markdown(f"- **{plain(feed.source)}**: {plain(feed.error or '')}")
            if report.analysis_error:
                st.markdown(f"- **AI analysis** stopped early: {plain(report.analysis_error)}")


def news_page() -> None:
    service = get_service()
    service.refresh()
    st.title("Crypto news")
    show_last_run(service)

    query = st.text_input("Search", placeholder="For example: stablecoin regulation")
    columns = st.columns(4)
    days = PERIODS[columns[0].selectbox("Published in the last", PERIODS, index=1)]
    since = datetime.now(UTC) - timedelta(days=days)
    in_period = service.store.articles(since=since)
    mentions = Counter(coin for article in in_period for coin in article.coins)
    coin = columns[1].selectbox(
        "Coin", [c for c, _ in mentions.most_common()], index=None, placeholder="All"
    )
    source = columns[2].selectbox(
        "Source", sorted({a.source for a in in_period}), index=None, placeholder="All"
    )
    sentiment = columns[3].selectbox(
        "Sentiment", list(SENTIMENTS), index=None, placeholder="All", format_func=str.capitalize
    )

    if query.strip():
        articles = service.engine.search(
            query, limit=50, since=since, coin=coin, source=source, sentiment=sentiment
        )
    else:
        articles = service.store.articles(
            since=since, coin=coin, source=source, sentiment=sentiment
        )
    if not articles:
        st.info("No articles match. Try a longer period or fewer filters.")
        return

    show_sentiment_by_coin(articles)
    st.subheader("1 article" if len(articles) == 1 else f"{len(articles)} articles")
    shown = st.session_state.setdefault("shown", PAGE_SIZE)
    for article in articles[:shown]:
        show_article(article)
    if len(articles) > shown and st.button("Show more"):
        st.session_state.shown += PAGE_SIZE
        st.rerun()


def show_answer(answer: Answer) -> None:
    text = answer.text.replace("$", r"\$")  # Two prices in one line would become a formula.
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
    else:
        st.caption("This answer names no sources, so check it before you rely on it.")


def ask_page() -> None:
    service = get_service()
    st.title("Ask the news")
    st.caption(
        "AI answers based on the collected articles. They can be wrong. Not financial advice."
    )
    if not service.settings.llm_model:
        st.info("Questions are turned off because no language model is configured.")
        return

    history: list[tuple[str, Answer]] = st.session_state.setdefault("history", [])
    conversation: Conversation = st.session_state.setdefault("conversation", Conversation())
    for past_question, answer in history:
        st.chat_message("user").markdown(plain(past_question))
        with st.chat_message("assistant"):
            show_answer(answer)

    limit = service.settings.questions_per_session
    if len(history) >= limit:
        st.info(f"This conversation reached its limit of {limit} questions.")
        return
    question = st.chat_input("Ask about crypto news", max_chars=MAX_QUESTION_LENGTH)
    if not history and not question:
        question = st.pills("Try one of these", EXAMPLES)
    if not question:
        return

    st.chat_message("user").markdown(plain(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading the news…"):
                answer = run_async(service.ask(question, conversation))
        except AssistantError as error:
            st.error(str(error))
            return
    history.append((question, answer))
    st.rerun()
