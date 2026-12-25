"""The web app's pages: the news with filters, and questions about the news."""

import re
from datetime import UTC, datetime

import altair as alt
import streamlit as st

from crypto_news.api import ChatAnswer
from crypto_news.assistant import MAX_QUESTION_LENGTH, Answer
from crypto_news.client import ApiClient, ApiError
from crypto_news.config import bootstrap
from crypto_news.models import Article, RunReport, Sentiment
from crypto_news.store import Overview

PERIODS = {"24 hours": 1, "3 days": 3, "7 days": 7, "14 days": 14}
SENTIMENTS: dict[Sentiment, str] = {
    "bullish": ":blue-badge[▲ Bullish]",
    "neutral": ":gray-badge[● Neutral]",
    "bearish": ":red-badge[▼ Bearish]",
}
# Bullish and bearish, distinguishable with colour blindness.
CHART_COLORS = {"light": ("#257de0", "#ec4647"), "dark": ("#338ced", "#eb6263")}
CHART_COINS = 8
PAGE_SIZE = 25
MAX_LISTED = 200
SEARCH_RESULTS = 50
EXAMPLES = (
    "What were the biggest stories today?",
    "What is the latest on Bitcoin ETFs?",
    "Were there any hacks or exploits this week?",
)


@st.cache_resource
def get_client() -> ApiClient:
    settings = bootstrap()
    return ApiClient.connect(settings.api_url, settings.api_key)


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


def show_sentiment_by_coin(overview: Overview) -> None:
    leaning = [c for c in overview.coins if c.bullish or c.bearish]
    leaning.sort(key=lambda c: c.bullish + c.bearish, reverse=True)
    shown = leaning[:CHART_COINS]
    if not shown:
        return
    coins = [c.coin for c in shown]

    rows = [
        {"Coin": c.coin, "Sentiment": name, "Articles": count, "position": side * count}
        for c in shown
        for name, count, side in (("Bullish", c.bullish, 1), ("Bearish", c.bearish, -1))
        if count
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
        st.dataframe([c.model_dump() for c in shown], hide_index=True)


def show_last_run(report: RunReport | None) -> None:
    if not report:
        return
    if report.sample:
        st.info("You are looking at invented sample articles, not real news.")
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
    st.title("Crypto news")
    try:
        with st.spinner("Loading the news…"):
            _news(get_client())
    except ApiError as error:
        st.error(str(error))


def _news(client: ApiClient) -> None:
    show_last_run(client.health().last_run)

    query = st.text_input("Search", placeholder="For example: stablecoin regulation", max_chars=200)
    columns = st.columns(4)
    hours = 24 * PERIODS[columns[0].selectbox("Published in the last", PERIODS, index=1)]
    period = client.overview(hours=hours)
    filters = {
        "hours": hours,
        "coin": columns[1].selectbox(
            "Coin", [c.coin for c in period.coins], index=None, placeholder="All"
        ),
        "source": columns[2].selectbox("Source", period.sources, index=None, placeholder="All"),
        "sentiment": columns[3].selectbox(
            "Sentiment", list(SENTIMENTS), index=None, placeholder="All", format_func=str.capitalize
        ),
    }

    shown = st.session_state.setdefault("shown", PAGE_SIZE)
    if query.strip():
        articles = client.articles(q=query, limit=SEARCH_RESULTS, **filters)
        total = len(articles)
    else:
        overview = client.overview(**filters)
        articles = client.articles(limit=min(shown, MAX_LISTED), **filters)
        total = overview.articles
        show_sentiment_by_coin(overview)
    if not articles:
        st.info("No articles match. Try a longer period or fewer filters.")
        return

    st.subheader("1 article" if total == 1 else f"{total} articles")
    for article in articles[:shown]:
        show_article(article)
    if shown < min(total, MAX_LISTED) and st.button("Show more"):
        st.session_state.shown += PAGE_SIZE
        st.rerun()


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
    else:
        st.caption("This answer names no sources, so check it before you rely on it.")


def ask_page() -> None:
    st.title("Ask the news")
    st.caption(
        "AI answers based on the collected articles. They can be wrong. Not financial advice."
    )
    client = get_client()
    try:
        enabled = client.health().questions_enabled
    except ApiError as error:
        st.error(str(error))
        return
    if not enabled:
        st.info("Questions are turned off because no language model is configured.")
        return

    history: list[tuple[str, ChatAnswer]] = st.session_state.setdefault("history", [])
    if history and st.button("New conversation"):
        history.clear()
    for past_question, answer in history:
        st.chat_message("user").markdown(plain(past_question))
        with st.chat_message("assistant"):
            show_answer(answer)

    question = st.chat_input("Ask about crypto news", max_chars=MAX_QUESTION_LENGTH)
    if not history and not question:
        question = st.pills("Try one of these", EXAMPLES)
    if not question:
        return

    st.chat_message("user").markdown(plain(question))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Reading the news…"):
                conversation_id = history[-1][1].conversation_id if history else None
                answer = client.ask(question, conversation_id)
        except ApiError as error:
            st.error(str(error))
            return
    history.append((question, answer))
    st.rerun()
