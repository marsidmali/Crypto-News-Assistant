import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from crypto_news.news.feeds import canonical_url, fetch_all, html_to_text, parse_feed

NOW = datetime(2026, 1, 10, 12, tzinfo=UTC)


def rss(*items: str) -> bytes:
    return (
        '<?xml version="1.0"?><rss version="2.0" '
        'xmlns:content="http://purl.org/rss/1.0/modules/content/"><channel><title>T</title>'
        + "".join(f"<item>{item}</item>" for item in items)
        + "</channel></rss>"
    ).encode()


def test_parses_an_entry_and_keeps_the_full_text_out_of_the_excerpt() -> None:
    [article] = parse_feed(
        "CoinDesk",
        rss(
            "<title>Bitcoin &amp;amp; ETFs</title><link>https://x.test/a?utm_source=rss&amp;id=7</link>"
            "<pubDate>Sat, 10 Jan 2026 13:00:00 +0200</pubDate>"
            "<description>&lt;p&gt;Short &lt;b&gt;intro&lt;/b&gt;&lt;/p&gt;</description>"
            "<content:encoded><![CDATA[<p>Full</p><script>evil()</script><p>story</p>]]></content:encoded>"
        ),
        NOW,
    )
    assert article.title == "Bitcoin & ETFs"
    assert article.url == "https://x.test/a?id=7"
    assert article.published_at == datetime(2026, 1, 10, 11, tzinfo=UTC)
    assert article.excerpt == "Short intro"
    assert article.body == "Full story"


def test_long_text_without_a_summary_is_cut_to_an_excerpt() -> None:
    [article] = parse_feed(
        "S",
        rss(
            "<title>T</title><link>https://x.test/a</link>"
            f"<description>{'word ' * 200}</description>"
        ),
        NOW,
    )
    assert len(article.excerpt) <= 301
    assert article.excerpt.endswith("word…")
    assert len(article.body) > 900


def test_missing_and_future_dates_become_now() -> None:
    articles = parse_feed(
        "S",
        rss(
            "<title>A</title><link>https://x.test/a</link>",
            "<title>B</title><link>https://x.test/b</link>"
            "<pubDate>Fri, 01 Jan 2027 00:00:00 GMT</pubDate>",
        ),
        NOW,
    )
    assert [a.published_at for a in articles] == [NOW, NOW]


def test_entries_without_a_web_link_or_title_are_skipped() -> None:
    articles = parse_feed(
        "S",
        rss(
            "<title>A</title><link>javascript:alert(1)</link>",
            "<link>https://x.test/untitled</link>",
            "<title>C</title><link>https://x.test/c</link>",
        ),
        NOW,
    )
    assert [a.title for a in articles] == ["C"]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://x.test/a?utm_medium=rss&UTM_Source=b#top", "https://x.test/a"),
        ("  http://x.test/a?b=1  ", "http://x.test/a?b=1"),
        (
            "https://x.test/a>![x](http://evil.test)",
            "https://x.test/a%3E%21%5Bx%5D%28http://evil.test%29",
        ),
        ("https://x.test/caf%C3%A9", "https://x.test/caf%C3%A9"),
        ("https://x.test>evil/a", None),
        ("https://[broken/a", None),
        ("data:text/html,hi", None),
        ("", None),
    ],
)
def test_canonical_url(url: str, expected: str | None) -> None:
    assert canonical_url(url) == expected


def test_html_to_text_separates_blocks() -> None:
    assert html_to_text("<p>One</p><p>Two &lt;3</p>") == "One Two <3"


def test_one_failing_feed_does_not_stop_the_others() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        match request.url.host:
            case "good.test":
                return httpx.Response(
                    200, content=rss("<title>A</title><link>https://good.test/a</link>")
                )
            case "blocked.test":
                return httpx.Response(403)
            case "html.test":
                return httpx.Response(200, text="<html><body>Please log in</body></html>")
        raise httpx.ConnectTimeout("too slow")

    feeds = {name: f"https://{name}.test/" for name in ("good", "blocked", "html", "slow")}
    statuses, articles = asyncio.run(fetch_all(feeds, httpx.MockTransport(respond)))

    assert [a.title for a in articles] == ["A"]
    errors = {status.source: status.error for status in statuses}
    assert errors == {
        "good": None,
        "blocked": "HTTP 403",
        "html": "ValueError: the response contains no feed entries",
        "slow": "ConnectTimeout: too slow",
    }
