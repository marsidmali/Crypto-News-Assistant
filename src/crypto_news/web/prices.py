"""The moving strip of prices, and the chart of a coin."""

from collections.abc import Sequence
from html import escape
from importlib.resources import files

import altair as alt
import streamlit as st
from streamlit.components.v2.types import ComponentRenderer

from crypto_news.api.market import History, Period, Quote, format_price, format_volume
from crypto_news.web.client import ApiClient, ApiError
from crypto_news.web.formatting import BEARISH_COLOR, BULLISH_COLOR, LABEL_COLOR, icon, svg_address

# The period, and how to write its times below the chart and next to a price.
CHART_PERIODS: dict[str, tuple[Period, str, str]] = {
    "24 hours": ("day", "%H:%M", "%d %b, %H:%M"),
    "7 days": ("week", "%a %d %b", "%a %d %b, %H:%M"),
    "30 days": ("month", "%d %b", "%d %b, %H:%M"),
    "1 year": ("year", "%b %Y", "%d %b %Y"),
}


@st.cache_resource
def get_market_strip() -> ComponentRenderer:
    """Registered on first use, because Streamlit has to be running."""
    return st.components.v2.component(
        "market_strip",
        html='<div class="market"><div class="track"></div></div>',
        js=(files("crypto_news.web") / "static" / "market.js").read_text(encoding="utf-8"),
        isolate_styles=False,
    )


def sparkline(values: Sequence[float], color: str) -> str:
    """A small line chart as an image address."""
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
    return svg_address(svg)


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


def _close_chart() -> None:
    st.session_state["coin"] = None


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
        choice = choice.container(
            horizontal=True, horizontal_alignment="right", vertical_alignment="center"
        )
        label = choice.segmented_control(
            "Period of the chart",
            list(CHART_PERIODS),
            default="24 hours",
            required=True,
            key="chart-period",
            label_visibility="collapsed",
        )
        choice.button(
            "",
            icon=":material/close:",
            help="Close the chart",
            key="close-chart",
            on_click=_close_chart,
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
    return alt.layer(area, line, dot, pointer).properties(height=260, background="transparent")
