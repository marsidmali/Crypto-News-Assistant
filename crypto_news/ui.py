"""The web app's page: prices, the briefing, the assistant and the news."""

import re
import time
from collections.abc import Collection, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import escape
from importlib.resources import as_file, files
from urllib.parse import quote as percent_encode

import altair as alt

# Altair fails if another visitor's thread is still importing pandas, so import it up front.
import pandas  # noqa: F401
import streamlit as st
from starlette.requests import Request
from starlette.responses import Response
from streamlit.components.v2.types import ComponentRenderer

from crypto_news.api import ChatAnswer
from crypto_news.assistant import MAX_QUESTION_LENGTH, Answer
from crypto_news.client import ApiClient, ApiError
from crypto_news.config import bootstrap
from crypto_news.market import History, Period, Quote, format_price, format_volume
from crypto_news.models import Briefing, RunReport, Sentiment, Story
from crypto_news.store import DaySentiment, Overview

PERIODS = {"24 hours": 1, "3 days": 3, "7 days": 7, "14 days": 14}
# The period, and how to write its times below the chart and next to a price.
CHART_PERIODS: dict[str, tuple[Period, str, str]] = {
    "24 hours": ("day", "%H:%M", "%d %b, %H:%M"),
    "7 days": ("week", "%a %d %b", "%a %d %b, %H:%M"),
    "30 days": ("month", "%d %b", "%d %b, %H:%M"),
    "1 year": ("year", "%b %Y", "%d %b %Y"),
}
SENTIMENTS: dict[Sentiment, str] = {
    "bullish": "▲ Bullish",
    "neutral": "● Neutral",
    "bearish": "▼ Bearish",
}
# With arrows, labels and sides, these also work for colour-blind readers.
BULLISH_COLOR, BEARISH_COLOR = "#00a888", "#eb6263"
LABEL_COLOR = "#a5b1c7"
CHART_COINS = 8
PAGE_SIZE = 15
MAX_LISTED = 200
CHAT_HEIGHT = 380
USER_ICON, ASSISTANT_ICON = ":material/person:", ":material/auto_awesome:"
EXAMPLES = (
    "What were the biggest stories today?",
    "Why did Bitcoin's price move today?",
    "Were there any hacks or exploits this week?",
)


@st.cache_resource
def get_market_strip() -> ComponentRenderer:
    """Registered on first use, because Streamlit has to be running."""
    return st.components.v2.component(
        "market_strip",
        html='<div class="market"><div class="track"></div></div>',
        js=(files("crypto_news") / "market.js").read_text(encoding="utf-8"),
        isolate_styles=False,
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


def icon(symbol: str) -> str:
    return f'<img src="logos/{percent_encode(symbol)}" alt="" loading="lazy">'


def logo(request: Request) -> Response:
    """Answers the browser's requests for the images above."""
    try:
        found = get_client().market_logo(request.path_params["symbol"])
    except ApiError:
        return Response(status_code=404)
    headers = {name: found.headers[name] for name in ("content-type", "cache-control")}
    return Response(found.content, headers=headers)


def wake(request: Request) -> Response:
    """Starts the API and the database if they sleep, and loads the prices.

    Other sites can call it, and repeat it if it fails.
    """
    try:
        get_client().health()
        get_client().market()
        status = 200
    except ApiError:
        status = 503
    headers = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"}
    return Response(status_code=status, headers=headers)


def sparkline(values: Sequence[float], color: str) -> str:
    """A small line chart as an image address. Streamlit removes SVG elements from HTML."""
    low, high = min(values), max(values)
    height, step = (high - low) or 1, 100 / max(len(values) - 1, 1)
    points = " ".join(
        f"{i * step:.1f},{26 - 24 * (value - low) / height:.1f}" for i, value in enumerate(values)
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 28" preserveAspectRatio="none">'
        f'<polygon points="0,28 {points} 100,28" fill="{color}" opacity="0.15"/>'
        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" '
        'vector-effect="non-scaling-stroke"/></svg>'
    )
    return f"data:image/svg+xml,{percent_encode(svg)}"


def price_heading(quote: Quote, change_percent: float) -> str:
    arrow, direction = ("▲", "up") if change_percent >= 0 else ("▼", "down")
    return (
        f'<div class="name {direction}">{icon(quote.symbol)}<b>{escape(quote.symbol)}</b>'
        f'<span class="change">{arrow} {abs(change_percent):.2f}%</span></div>'
        f'<div class="price">{format_price(quote.price)}</div>'
    )


def quote_card(quote: Quote, chosen: bool) -> str:
    chart = sparkline(quote.day, BULLISH_COLOR if quote.change_percent >= 0 else BEARISH_COLOR)
    return (
        f'<div class="quote{" chosen" if chosen else ""}" data-symbol="{escape(quote.symbol)}">'
        f"{price_heading(quote, quote.change_percent)}"
        f'<img class="day" src="{chart}" alt="{escape(quote.symbol)}, last 24 hours" '
        'draggable="false"></div>'
    )


def _choose_picked_coin() -> None:
    st.session_state["coin"] = st.session_state["market"]["picked"]


@st.fragment(run_every=60)
def show_market(client: ApiClient) -> None:
    try:
        quotes, coins = client.market(), client.market_coins()
    except ApiError:
        return
    if not quotes:
        return
    symbols = sorted(coin.symbol for coin in coins)
    if st.session_state.get("coin") not in symbols:
        st.session_state["coin"] = None
    chosen = st.session_state["coin"]
    cards = "".join(quote_card(quote, quote.symbol == chosen) for quote in quotes)
    get_market_strip()(data={"cards": cards}, key="market", on_picked_change=_choose_picked_coin)
    note, lookup = st.columns([3, 1], vertical_alignment="center")
    note.caption(
        "The most traded coins, with their change and chart over 24 hours. "
        "Data by [Binance](https://www.binance.com)."
    )
    lookup.selectbox(
        "Look up a coin",
        symbols,
        index=None,
        key="coin",
        placeholder=f"Look up any of {len(coins)} coins",
        label_visibility="collapsed",
    )
    if chosen:
        show_coin(client, chosen)


def show_coin(client: ApiClient, symbol: str) -> None:
    with st.container(border=True, key="coin-chart"):
        heading, choice = st.columns([2, 3])
        choice = choice.container(horizontal=True, horizontal_alignment="right")
        label = choice.segmented_control(
            "Period of the chart",
            list(CHART_PERIODS),
            default="24 hours",
            required=True,
            key="chart-period",
            label_visibility="collapsed",
        )
        period, axis_format, time_format = CHART_PERIODS[label]
        try:
            history = client.market_history(symbol, period)
        except ApiError as error:
            st.error(str(error))
            return
        heading.html(
            f'<div class="full">{price_heading(history.quote, history.change_percent)}</div>'
        )
        st.altair_chart(price_chart(history, axis_format, time_format), width="stretch")
        facts = {
            f"Lowest in {label}": format_price(history.low),
            f"Highest in {label}": format_price(history.high),
            f"Traded in {label}": format_volume(history.volume),
        }
        rows = [f"<div><dt>{name}</dt><dd>{fact}</dd></div>" for name, fact in facts.items()]
        st.html(f"<dl>{''.join(rows)}</dl>")


def price_chart(
    history: History, axis_format: str, time_format: str
) -> alt.LayerChart | alt.FacetChart:
    """A line with the time and price at the pointer. The browser shows times in its own zone."""
    color = BULLISH_COLOR if history.change_percent >= 0 else BEARISH_COLOR
    values = [
        {
            "time": point.time.timestamp() * 1000,
            "price": point.price,
            "Price": format_price(point.price),
        }
        for point in history.points
    ]
    prices = [point.price for point in history.points]
    margin = 0.08 * (max(prices) - min(prices)) or 0.01 * max(prices)
    bottom, top = min(prices) - margin, max(prices) + margin
    base = alt.Chart(alt.InlineData(values=values)).encode(
        x=alt.X("time:T", axis=alt.Axis(title=None, format=axis_format, grid=False, tickCount=6)),
        y=alt.Y(
            "price:Q",
            axis=alt.Axis(title=None, format="$,.6~r", tickCount=5),
            scale=alt.Scale(domain=[bottom, top], nice=False),
        ),
    )
    nearest = alt.selection_point(
        on="pointermove", clear="pointerout", nearest=True, fields=["time"], empty=False
    )
    area = base.mark_area(color=color, opacity=0.15).encode(y2=alt.datum(bottom))
    line = base.mark_line(color=color, strokeWidth=2)
    pointer = (
        base.mark_rule(color=LABEL_COLOR)
        .encode(
            y=alt.value(0),
            y2=alt.value("height"),
            opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)),
            tooltip=[alt.Tooltip("time:T", title="Time", format=time_format), "Price:N"],
        )
        .add_params(nearest)
    )
    dot = base.mark_point(color=color, filled=True, size=70).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    )
    return alt.layer(area, line, dot, pointer).properties(height=260)


def show_story(story: Story, traded: Collection[str]) -> None:
    article = story.article
    with st.container(border=True, key=f"story-{article.sentiment}-{article.id}"):
        details = [f"<span>{escape(article.source)} · {age(article.published_at)}</span>"]
        if article.sentiment:
            label = SENTIMENTS[article.sentiment]
            details.append(f'<span class="tag {article.sentiment}">{label}</span>')
        details += [
            f'<span class="tag">{icon(coin) if coin in traded else ""}{escape(coin)}</span>'
            for coin in article.coins[:4]
        ]
        st.html(f'<div class="details">{"".join(details)}</div>')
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


def page() -> None:
    st.set_page_config(page_title="Crypto News Assistant", page_icon="📈", layout="wide")
    with as_file(files("crypto_news") / "style.css") as style:
        st.html(style)
    st.title("Crypto News Assistant")
    try:
        with st.spinner("Loading the news…"):
            _page(get_client())
    except ApiError as error:
        st.error(str(error))


def _page(client: ApiClient) -> None:
    health = client.health()
    show_market(client)
    report = health.last_run
    if not report:
        st.info("The first news is being collected. Reload the page in a minute.")
        return

    briefing = client.briefing()
    if briefing:
        left, right = st.columns([3, 2])
        with left:
            show_briefing(briefing)
        with right:
            show_chat(client, health.questions_enabled)
    else:
        show_chat(client, health.questions_enabled)
    st.caption(f"News updated {age(report.finished_at)}")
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
    found = client.stories(q=query.strip() or None, limit=min(shown, MAX_LISTED), **filters)
    news, charts = st.columns([2, 1], gap="large")
    with charts:
        show_charts(client.overview(**filters), client.trend(**filters), coin)
        show_problems(report)
    with news:
        if not found.stories:
            st.info("Nothing found. Try other words, a longer period or fewer filters.")
            return
        st.markdown("##### 1 story" if found.total == 1 else f"##### {found.total} stories")
        traded = {coin.symbol for coin in client.market_coins()}
        for story in found.stories:
            show_story(story, traded)
        if shown < min(found.total, MAX_LISTED) and st.button("Show more"):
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
    with st.container(border=True, key="chat"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            st.subheader("Ask the assistant", width="content")
            if chat:
                icon_name = ":material/edit_square:"
                st.button("New chat", icon=icon_name, type="tertiary", on_click=_start_new_chat)
        with st.container(height=CHAT_HEIGHT if chat else "content", border=False):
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
