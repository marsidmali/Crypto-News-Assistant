from pathlib import Path

import httpx
from conftest import MakeArticle

from crypto_news.snapshot import SnapshotSync
from crypto_news.store import Store


class Host:
    """Serves whatever bytes it holds, with an ETag, like raw.githubusercontent.com."""

    def __init__(self) -> None:
        self.content = b""
        self.status = 200
        self.log: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        etag = f'"{hash(self.content)}"'
        status = 304 if request.headers.get("if-none-match") == etag else self.status
        self.log.append(status)
        return httpx.Response(status, content=self.content, headers={"etag": etag})


def publish(host: Host, folder: Path, *articles: object) -> None:
    source = Store(folder / "published.db")
    source.add(articles)  # type: ignore[arg-type]
    host.content = source.path.read_bytes()


def test_downloads_once_then_only_when_changed(tmp_path: Path, make_article: MakeArticle) -> None:
    host, local = Host(), tmp_path / "local" / "news.db"
    publish(host, tmp_path, make_article("a"))
    sync = SnapshotSync("https://host.test/db", local, 0, httpx.MockTransport(host))

    sync.refresh()
    sync.refresh()
    assert host.log == [200, 304]
    assert [a.id for a in Store(local).articles()] == ["a"]

    publish(host, tmp_path, make_article("b"))
    sync.refresh()
    assert {a.id for a in Store(local).articles()} == {"a", "b"}
    assert [p.name for p in local.parent.iterdir()] == ["news.db"]


def test_waits_for_the_refresh_interval(tmp_path: Path, make_article: MakeArticle) -> None:
    host = Host()
    publish(host, tmp_path, make_article("a"))
    transport = httpx.MockTransport(host)
    sync = SnapshotSync("https://host.test/db", tmp_path / "local.db", 600, transport)
    sync.refresh()
    sync.refresh()
    assert host.log == [200]


def test_a_bad_download_keeps_the_previous_copy(tmp_path: Path, make_article: MakeArticle) -> None:
    host, local = Host(), tmp_path / "local.db"
    publish(host, tmp_path, make_article("a"))
    sync = SnapshotSync("https://host.test/db", local, 0, httpx.MockTransport(host))
    sync.refresh()

    for status, content in ((200, b"<html>not a database</html>"), (200, b""), (500, b"oops")):
        host.status, host.content = status, content
        sync.refresh()
        assert [a.id for a in Store(local).articles()] == ["a"]
