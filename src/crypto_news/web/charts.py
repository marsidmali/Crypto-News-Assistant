"""The charts of the sentiment."""

import altair as alt
import streamlit as st

from crypto_news.storage.store import DaySentiment, Overview
from crypto_news.web.formatting import BEARISH_COLOR, BULLISH_COLOR, LABEL_COLOR, plain

CHART_COINS = 8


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
    chart = alt.layer(bars, right, left).properties(height=alt.Step(26), background="transparent")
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
