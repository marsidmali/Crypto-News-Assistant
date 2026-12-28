"""The briefing, the key numbers and the stories."""

from collections.abc import Collection
from html import escape

import streamlit as st

from crypto_news.models import Briefing, RunReport, Sentiment, Story
from crypto_news.storage.store import Overview
from crypto_news.web.formatting import age, icon, link, plain

SENTIMENTS: dict[Sentiment, str] = {
    "bullish": "▲ Bullish",
    "neutral": "● Neutral",
    "bearish": "▼ Bearish",
}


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
    with st.container(border=True, key="briefing", height="stretch"):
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
    numbers = st.container(key="numbers").columns(4)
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


def show_problems(report: RunReport) -> None:
    failed = [feed for feed in report.feeds if feed.error]
    if failed or report.analysis_error:
        with st.expander("Problems in the last update"):
            for feed in failed:
                st.markdown(f"- **{plain(feed.source)}**: {plain(feed.error or '')}")
            if report.analysis_error:
                st.markdown(f"- **AI analysis** stopped early: {plain(report.analysis_error)}")
