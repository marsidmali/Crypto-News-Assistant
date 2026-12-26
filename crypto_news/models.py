"""Data types passed between the pipeline, the store and the user interfaces."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

Sentiment = Literal["bullish", "neutral", "bearish"]


MAX_SUMMARY_LENGTH = 600

# Models sometimes return a coin's name instead of its ticker.
_TICKERS = {
    "AVALANCHE": "AVAX",
    "BITCOIN": "BTC",
    "BITCOIN CASH": "BCH",
    "CARDANO": "ADA",
    "CHAINLINK": "LINK",
    "DOGECOIN": "DOGE",
    "ETHER": "ETH",
    "ETHEREUM": "ETH",
    "HYPERLIQUID": "HYPE",
    "LITECOIN": "LTC",
    "MONERO": "XMR",
    "POLKADOT": "DOT",
    "RIPPLE": "XRP",
    "SHIBA INU": "SHIB",
    "SOLANA": "SOL",
    "STELLAR": "XLM",
    "TETHER": "USDT",
    "TONCOIN": "TON",
    "TRON": "TRX",
    "UNISWAP": "UNI",
    "ZCASH": "ZEC",
}


def _clean_tickers(tickers: list[str]) -> list[str]:
    names = (ticker.strip().lstrip("$").upper() for ticker in tickers)
    cleaned = (_TICKERS.get(name, name) for name in names)
    return list(dict.fromkeys(t for t in cleaned if t.isalnum() and len(t) <= 10))


def _end_at_a_sentence(text: str) -> str:
    """Shorten a text that is too long after its last sentence that fits."""
    text = text.strip()
    if len(text) <= MAX_SUMMARY_LENGTH:
        return text
    start = text[:MAX_SUMMARY_LENGTH]
    sentences, stop, _ = start.rpartition(". ")
    return sentences + "." if stop else start.rsplit(" ", 1)[0] + "…"


class ArticleAnalysis(BaseModel):
    """What the LLM extracts from one article."""

    # No max_length: enforcing it on the server would cut a sentence in the middle.
    summary: Annotated[str, AfterValidator(_end_at_a_sentence)] = Field(
        description="At most 60 words, in your own words: what happened and why it matters."
    )
    sentiment: Sentiment = Field(
        description=(
            "What the news most likely means for the prices of the coins involved, or for the "
            "crypto market if it is about no coin. "
            "bullish: it favours a rise, for example adoption, inflows, approvals or a rally. "
            "bearish: it favours a fall, for example hacks, thefts, leaks, outages, rejections or "
            "selling, even if customers lost nothing. "
            "neutral: only if it favours neither, for example routine updates, rankings or signs "
            "that cancel out."
        )
    )
    coins: Annotated[list[str], AfterValidator(_clean_tickers)] = Field(
        max_length=10,
        description=(
            "Tickers, not names, of the coins the article is mainly about: BTC for Bitcoin, ETH "
            "for Ethereum or ether. No companies or exchanges. Empty if it is about no coin."
        ),
    )


class Article(BaseModel):
    id: str
    url: str
    title: str
    source: str
    published_at: datetime
    excerpt: str
    summary: str | None = None
    sentiment: Sentiment | None = None
    coins: list[str] = []
    story_id: str | None = None

    @property
    def text(self) -> str:
        """The best short description available: our summary, else the publisher's excerpt."""
        return self.summary or self.excerpt


class FetchedArticle(Article):
    """An article fresh from a feed.

    `body` can hold the publisher's full text. It is only used in memory for analysis and never
    stored, because the database is published and the text is the publisher's.
    """

    body: str = ""


class Story(BaseModel):
    """Articles from any number of sources about the same event."""

    article: Article
    others: list[Article] = []

    @property
    def sources(self) -> set[str]:
        return {self.article.source, *(article.source for article in self.others)}


def group_stories(articles: list[Article]) -> list[Story]:
    """Group articles by event, in the order of each event's first article."""
    groups: dict[str, list[Article]] = {}
    for article in articles:
        groups.setdefault(article.story_id or article.id, []).append(article)
    stories = []
    for group in groups.values():
        lead = next((article for article in group if article.summary), group[0])
        stories.append(Story(article=lead, others=[a for a in group if a is not lead]))
    return stories


class Link(BaseModel):
    title: str
    url: str
    source: str


class Topic(BaseModel):
    title: str
    text: str
    links: list[Link]


class Briefing(BaseModel):
    overview: str
    topics: list[Topic]


class FeedStatus(BaseModel):
    source: str
    articles: int = 0
    error: str | None = None


class RunReport(BaseModel):
    finished_at: datetime
    new_articles: int
    analysed: int
    analysis_error: str | None = None
    feeds: list[FeedStatus]
    briefing: Briefing | None = None
