"""Collects articles from the publishers' RSS feeds.

RSS is a published, stable format. The first version of this project scraped a web page by its
generated CSS class names and broke as soon as the site was rebuilt.
"""

import asyncio
import calendar
import hashlib
import logging
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import feedparser
import httpx

from crypto_news.models import FeedStatus, FetchedArticle

logger = logging.getLogger(__name__)

FEEDS = {
    "BeInCrypto": "https://beincrypto.com/feed/",
    "Bitcoin Magazine": "https://bitcoinmagazine.com/feed",
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "CryptoPotato": "https://cryptopotato.com/feed/",
    "CryptoSlate": "https://cryptoslate.com/feed/",
    "Decrypt": "https://decrypt.co/feed",
    "NewsBTC": "https://www.newsbtc.com/feed/",
    "The Block": "https://www.theblock.co/rss.xml",
    "U.Today": "https://u.today/rss",
}

USER_AGENT = "CryptoNewsAssistant/2.0 (RSS reader)"
EXCERPT_LENGTH = 300


class _TextExtractor(HTMLParser):
    _SKIPPED = frozenset({"script", "style", "figcaption"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._skip_depth += tag in self._SKIPPED

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIPPED and self._skip_depth:
            self._skip_depth -= 1
        self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    extractor = _TextExtractor()
    extractor.feed(html)
    extractor.close()
    return " ".join("".join(extractor.parts).split())


def canonical_url(url: str) -> str | None:
    """Drop tracking parameters so one article has one URL. None if it is not a web link.

    The result has no characters that could end a Markdown or HTML link early.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not re.fullmatch(r"[\w.:-]+", parts.netloc):
        return None
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    path = quote(parts.path, safe="/%:@,;=+~")
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), ""))


def _shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _parse_entry(source: str, entry: Any, now: datetime) -> FetchedArticle | None:
    url = canonical_url(entry.get("link", ""))
    title = html_to_text(entry.get("title", ""))
    if not url or not title:
        return None

    published = entry.get("published_parsed") or entry.get("updated_parsed")
    published_at = datetime.fromtimestamp(calendar.timegm(published), UTC) if published else now
    summary = html_to_text(entry.get("summary", ""))
    content = " ".join(html_to_text(part.get("value", "")) for part in entry.get("content", []))
    return FetchedArticle(
        id=hashlib.sha256(url.encode()).hexdigest()[:16],
        url=url,
        title=title,
        source=source,
        published_at=min(published_at, now),
        excerpt=_shorten(summary or content, EXCERPT_LENGTH),
        body=content or summary,
    )


def parse_feed(source: str, content: bytes, now: datetime) -> list[FetchedArticle]:
    parsed = feedparser.parse(content)
    if not parsed.entries:
        raise ValueError("the response contains no feed entries")
    articles = (_parse_entry(source, entry, now) for entry in parsed.entries)
    return [article for article in articles if article]


async def _fetch_feed(
    client: httpx.AsyncClient, source: str, url: str
) -> tuple[FeedStatus, list[FetchedArticle]]:
    try:
        response = await client.get(url)
        response.raise_for_status()
        articles = parse_feed(source, response.content, datetime.now(UTC))
    except (httpx.HTTPError, ValueError) as error:
        reason = (
            f"HTTP {error.response.status_code}"
            if isinstance(error, httpx.HTTPStatusError)
            else f"{type(error).__name__}: {error}"
        )
        logger.warning("Feed %s failed: %s", source, reason)
        return FeedStatus(source=source, error=reason), []
    return FeedStatus(source=source, articles=len(articles)), articles


async def fetch_all(
    feeds: dict[str, str] = FEEDS, transport: httpx.AsyncBaseTransport | None = None
) -> tuple[list[FeedStatus], list[FetchedArticle]]:
    """Fetch every feed concurrently. A failing feed is reported and never stops the others."""
    async with httpx.AsyncClient(
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
        timeout=20,
        transport=transport or httpx.AsyncHTTPTransport(retries=2),
    ) as client:
        results = await asyncio.gather(*(_fetch_feed(client, s, u) for s, u in feeds.items()))
    return [status for status, _ in results], [a for _, articles in results for a in articles]
