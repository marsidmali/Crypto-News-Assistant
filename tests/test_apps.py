"""The API and the web app, running on a real database and Pydantic AI's offline test model."""

from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import streamlit as st
from conftest import MakeArticle
from fastapi.testclient import TestClient
from pydantic_ai.models import infer_model
from streamlit.testing.v1 import AppTest

from crypto_news import cli
from crypto_news.api import app
from crypto_news.config import bootstrap, get_settings
from crypto_news.models import ArticleAnalysis, FeedStatus, RunReport
from crypto_news.service import DailyQuota
from crypto_news.store import Store

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


@pytest.fixture(autouse=True)
def environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_article: MakeArticle
) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "news.db"))
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("QUESTIONS_PER_DAY", "2")
    monkeypatch.delenv("SNAPSHOT_URL", raising=False)
    get_settings.cache_clear()
    st.cache_resource.clear()

    store = Store(tmp_path / "news.db")
    store.add(
        [
            make_article("a", "Bitcoin [rallies](https://evil.test) to $90,000"),
            make_article("b", "Ethereum upgrade", source="Decrypt"),
        ]
    )
    store.save_analysis(
        "a", ArticleAnalysis(summary="BTC rose.", sentiment="bullish", coins=["BTC"])
    )
    feeds = [
        FeedStatus(source="CoinDesk", articles=2),
        FeedStatus(source="U.Today", error="HTTP 403"),
    ]
    store.save_run(
        RunReport(finished_at=datetime.now(UTC), new_articles=2, analysed=1, feeds=feeds)
    )
    yield
    get_settings.cache_clear()
    st.cache_resource.clear()


def test_api_lists_and_searches_articles() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json()["last_run"]["new_articles"] == 2
        assert len(client.get("/articles").json()) == 2
        assert [a["id"] for a in client.get("/articles", params={"coin": "btc"}).json()] == ["a"]
        assert [a["id"] for a in client.get("/articles", params={"q": "ethereum"}).json()] == ["b"]
        assert client.get("/articles", params={"limit": 0}).status_code == 422


def test_api_answers_until_the_daily_limit() -> None:
    with TestClient(app) as client:
        codes = [client.post("/ask", json={"question": "Hi"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert client.post("/ask", json={"question": ""}).status_code == 422


def test_api_reports_that_questions_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "")
    with TestClient(app) as client:
        assert client.post("/ask", json={"question": "Hi"}).status_code == 503


def test_the_ask_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["crypto-news", "ask", "What happened?"])
    cli.main()
    assert "latest_news" in capsys.readouterr().out

    get_settings.cache_clear()
    monkeypatch.setenv("LLM_MODEL", "")
    with pytest.raises(SystemExit, match="1"):
        cli.main()


@pytest.mark.parametrize(
    ("key", "address", "expected"),
    [
        ("a-key", "", "https://ollama.com/v1"),
        ("", "", "http://localhost:11434/v1"),
        ("a-key", "http://my-server/v1", "http://my-server/v1"),
    ],
)
def test_an_ollama_key_selects_the_cloud(
    monkeypatch: pytest.MonkeyPatch, key: str, address: str, expected: str
) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", key)
    monkeypatch.setenv("OLLAMA_BASE_URL", address)
    bootstrap()
    provider = infer_model("ollama:gpt-oss:120b")
    assert provider.model_name == "gpt-oss:120b"
    assert str(provider.base_url).rstrip("/") == expected


def test_news_page_shows_articles_and_neutralises_their_markup() -> None:
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "BTC rose" in text
    assert r"Bitcoin \[rallies\]\(https\:\/\/evil\.test\) to \$90\,000" in text
    assert "Updated 0 min ago from 1 of 2 sources" in [c.value for c in page.caption]


def test_news_page_filters() -> None:
    page = AppTest.from_file(APP, default_timeout=30).run()
    page.selectbox[2].select("Decrypt").run()
    assert "1 article" in [s.value for s in page.subheader]
    page.text_input[0].input("nothing like this").run()
    assert not page.exception
    assert page.info[0].value.startswith("No articles match")


def test_ask_page_answers_and_keeps_the_conversation() -> None:
    def script() -> None:
        from crypto_news.ui import ask_page

        ask_page()

    page = AppTest.from_function(script, default_timeout=30).run()
    page.chat_input[0].set_value("What happened?").run()
    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    page.chat_input[0].set_value("And then?").run()
    assert len(page.chat_message) == 4
    page.chat_input[0].set_value("One more?").run()
    assert page.error[0].value.startswith("Today's question limit")


def test_the_quota_starts_again_each_day() -> None:
    day = date(2026, 1, 1)
    quota = DailyQuota(1, today=lambda: day)
    assert [quota.take(), quota.take()] == [True, False]
    day = date(2026, 1, 2)
    assert quota.take()
