"""The web app's page, put together from its parts."""

from importlib.resources import as_file, files

# Altair fails if another visitor's thread is still importing pandas, so import it up front.
import pandas  # noqa: F401
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from crypto_news.models import RunReport
from crypto_news.web.charts import show_charts
from crypto_news.web.chat import show_chat
from crypto_news.web.client import ApiClient, ApiError, get_client
from crypto_news.web.formatting import age
from crypto_news.web.frame import TITLE, show_footer, show_header
from crypto_news.web.news import SENTIMENTS, show_briefing, show_numbers, show_problems, show_story
from crypto_news.web.prices import show_market

PERIODS = {"24 hours": 1, "3 days": 3, "7 days": 7, "14 days": 14}
PAGE_SIZE = 15
MAX_LISTED = 200


def page() -> None:
    st.set_page_config(page_title=TITLE, page_icon="📈", layout="wide")
    with as_file(files("crypto_news.web") / "static" / "style.css") as style:
        st.html(style)
    header = show_header()
    try:
        with st.spinner("Loading the news…"):
            _page(get_client(), header)
    except ApiError as error:
        st.error(str(error))
    show_footer()


def _page(client: ApiClient, header: DeltaGenerator) -> None:
    health = client.health()
    report = health.last_run
    if report:
        header.caption(
            f"News from {len(report.feeds)} sources, updated {age(report.finished_at)}",
            text_alignment="center",
        )
    show_market(client)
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
    show_numbers(client.overview(hours=24), client.stories(hours=24, limit=1).total, report)
    show_news(client, report)


@st.fragment
def show_news(client: ApiClient, report: RunReport) -> None:
    """What the search and the filters find. They update only this part of the page."""
    try:
        _news(client, report)
    except ApiError as error:
        st.error(str(error))


def _show_more() -> None:
    st.session_state.shown += PAGE_SIZE


def _news(client: ApiClient, report: RunReport) -> None:
    row = st.container(key="filters").columns([3, 1, 1, 1, 1])
    query = row[0].text_input(
        "Search",
        type="search",
        placeholder="A topic, coin or event",
        max_chars=200,
        icon=":material/search:",
        live="300ms",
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
        if shown < min(found.total, MAX_LISTED):
            st.button("Show more", on_click=_show_more)
