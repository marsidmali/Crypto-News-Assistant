"""Data types passed between the pipeline, the store and the user interfaces."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

Sentiment = Literal["bullish", "neutral", "bearish"]


def _clean_tickers(tickers: list[str]) -> list[str]:
    cleaned = (ticker.strip().lstrip("$").upper() for ticker in tickers)
    return list(dict.fromkeys(t for t in cleaned if t.isalnum() and len(t) <= 10))


class ArticleAnalysis(BaseModel):
    """What the LLM extracts from one article."""

    summary: str = Field(
        max_length=600,
        description="Two or three sentences in your own words: what happened and why it matters.",
    )
    sentiment: Sentiment = Field(
        description="The likely market reading of the news itself, not the article's tone."
    )
    coins: Annotated[list[str], AfterValidator(_clean_tickers)] = Field(
        max_length=10,
        description="Tickers of the coins the article is mainly about, e.g. BTC. Empty if none.",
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
