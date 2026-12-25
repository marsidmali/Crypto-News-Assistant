"""The web app's pages: the news with filters, and questions about the news."""

import re
from datetime import UTC, datetime

import altair as alt

# Altair fails if another visitor's thread is still importing pandas, so import it up front.
import pandas as pd
import streamlit as st

from crypto_news.api import ChatAnswer
from crypto_news.assistant import MAX_QUESTION_LENGTH, Answer
from crypto_news.client import ApiClient, ApiError
from crypto_news.config import bootstrap
from crypto_news.models import Briefing, RunReport, Sentiment, Story
from crypto_news.store import DaySentiment, Overview

PERIODS = {"24 hours": 1, "3 days": 3, "7 days": 7, "14 days": 14}
SENTIMENTS: dict[Sentiment, str] = {
    "bullish": ":green-badge[▲ Bullish]",
    "neutral": ":gray-badge[● Neutral]",
    "bearish": ":red-badge[▼ Bearish]",
}
# With arrows, labels and sides, these also work for colour-blind readers.
BULLISH_COLOR, BEARISH_COLOR = "#00a888", "#eb6263"
LABEL_COLOR = "#a5b1c7"
CHART_COINS = 8
PAGE_SIZE = 15
MAX_LISTED = 200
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


def link(text: str, url: str) -> str:
    return f"[{plain(text)}](<{url}>)"


def show_story(story: Story) -> None:
    article = story.article
    with st.container(border=True, key=f"story-{article.sentiment}-{article.id}"):
        details = [f":gray[{plain(article.source)} · {age(article.published_at)}]"]
        if article.sentiment:
            details.append(SENTIMENTS[article.sentiment])
        details += [f":gray-badge[{plain(coin)}]" for coin in article.coins[:4]]
        st.markdown(" ".join(details))
        st.markdown(f"##### {link(article.title, article.url)}")
        st.markdown(plain(article.text))
        others = {a.source: a for a in reversed(story.others) if a.source != article.source}
        if others:
            links = ", ".join(link(source, others[source].url) for source in sorted(others))
            st.markdown(
                f":gray[:material/newspaper: {len(story.sources)} sources. Also in] {links}"
            )


def show_briefing(briefing: Briefing) -> None:
    with st.container(border=True, key="briefing"):
        st.subheader("Today in 30 seconds")
        st.markdown(plain(briefing.overview))
        for topic in briefing.topics:
            links = ", ".join(link(item.source, item.url) for item in topic.links)
            st.markdown(f"- **{plain(topic.title)}**: {plain(topic.text)} :gray[Source:] {links}")
        st.caption("Written by AI from today's articles.")


def show_numbers(today: Overview, stories: int, report: RunReport) -> None:
    bullish = sum(coin.bullish for coin in today.coins)
    bearish = sum(coin.bearish for coin in today.coins)
    working = sum(not feed.error for feed in report.feeds)
    numbers = st.columns(4)
    numbers[0].metric("Stories in 24 hours", stories, border=True)
    numbers[1].metric(
        "Leaning bullish",
        f"{100 * bullish / (bullish + bearish):.0f}%" if bullish + bearish else "n/a",
        help="Share of bullish mentions among all bullish and bearish ones in 24 hours.",
        border=True,
    )
    numbers[2].metric(
        "Most mentioned coin", today.coins[0].coin if today.coins else "n/a", border=True
    )
    numbers[3].metric("Sources working", f"{working} of {len(report.feeds)}", border=True)


def show_sentiment_chart(title: str, note: str, rows: list[tuple[str, int, int]]) -> None:
    """Bearish counts to the left and bullish ones to the right, for each (label, +, -) row."""
    values = [
        {"Label": label, "Sentiment": name, "Articles": count, "position": side * count}
        for label, bullish, bearish in rows
        for name, count, side in (("Bullish", bullish, 1), ("Bearish", bearish, -1))
        if count
    ]
    base = alt.Chart(alt.InlineData(values=values)).encode(
        x=alt.X("position:Q", axis=None),
        y=alt.Y(
            "Label:N",
            sort=[label for label, _, _ in rows],
            axis=alt.Axis(title=None, ticks=False, domain=False),
        ),
        tooltip=["Label:N", "Sentiment:N", "Articles:Q"],
    )
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Sentiment:N",
            scale=alt.Scale(domain=["Bearish", "Bullish"], range=[BEARISH_COLOR, BULLISH_COLOR]),
            legend=alt.Legend(title=None, orient="top"),
        )
    )
    text = base.encode(text="Articles:Q")
    right = text.mark_text(align="left", dx=5, color=LABEL_COLOR)
    left = text.mark_text(align="right", dx=-5, color=LABEL_COLOR)
    right = right.transform_filter("datum.position > 0")
    left = left.transform_filter("datum.position < 0")
    st.markdown(f"##### {title}")
    st.caption(note)
    chart = alt.layer(bars, right, left).properties(height=alt.Step(26))
    st.altair_chart(chart, width="stretch", height="content")
    with st.expander("View as a table"):
        table = [{"": label, "Bullish": up, "Bearish": down} for label, up, down in rows]
        st.dataframe(pd.DataFrame(table), hide_index=True)


def show_charts(overview: Overview, trend: list[DaySentiment], coin: str | None) -> None:
    leaning = [c for c in overview.coins if c.bullish or c.bearish]
    leaning.sort(key=lambda c: c.bullish + c.bearish, reverse=True)
    if leaning:
        rows = [(c.coin, c.bullish, c.bearish) for c in leaning[:CHART_COINS]]
        show_sentiment_chart("Sentiment by coin", "Bearish and bullish articles", rows)
    days = [(f"{d.day:%d %b}", d.bullish, d.bearish) for d in trend if d.bullish or d.bearish]
    if len(days) > 1:
        about = f"Articles about {plain(coin)} per day" if coin else "All articles per day"
        show_sentiment_chart("Sentiment over time", about, days)


def show_problems(report: RunReport) -> None:
    failed = [feed for feed in report.feeds if feed.error]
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
    report = client.health().last_run
    if not report:
        st.info("The first news is being collected. Reload the page in a minute.")
        return
    st.caption(f"Updated {age(report.finished_at)}")
    if briefing := client.briefing():
        show_briefing(briefing)
    show_numbers(client.overview(hours=24), client.stories(hours=24, limit=1).total, report)

    row = st.columns([3, 1, 1, 1, 1])
    query = row[0].text_input(
        "Search", placeholder="A topic, coin or event", max_chars=200, icon=":material/search:"
    )
    hours = 24 * PERIODS[row[1].selectbox("Period", PERIODS, index=1)]
    period = client.overview(hours=hours)
    coin = row[2].selectbox("Coin", [c.coin for c in period.coins], index=None, placeholder="All")
    source = row[3].selectbox("Source", period.sources, index=None, placeholder="All")
    sentiment = row[4].selectbox(
        "Sentiment", list(SENTIMENTS), index=None, placeholder="All", format_func=str.capitalize
    )
    filters = {"hours": hours, "coin": coin, "source": source, "sentiment": sentiment}

    shown = st.session_state.setdefault("shown", PAGE_SIZE)
    page = client.stories(q=query.strip() or None, limit=min(shown, MAX_LISTED), **filters)
    news, charts = st.columns([2, 1], gap="large")
    with charts:
        show_charts(client.overview(**filters), client.trend(**filters), coin)
        show_problems(report)
    with news:
        if not page.stories:
            st.info("Nothing found. Try other words, a longer period or fewer filters.")
            return
        st.markdown("##### 1 story" if page.total == 1 else f"##### {page.total} stories")
        for story in page.stories:
            show_story(story)
        if shown < min(page.total, MAX_LISTED) and st.button("Show more"):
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
