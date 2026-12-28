"""The API and the web app, running on a real database and Pydantic AI's offline test model."""

import runpy
import struct
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from threading import Event
from typing import Any
from uuid import UUID

import httpx
import pytest
from conftest import MakeArticle, binance
from fastapi.testclient import TestClient
from pydantic_ai.models import infer_model
from streamlit.testing.v1 import AppTest

from crypto_news import cli
from crypto_news.api.app import app
from crypto_news.api.market import Market
from crypto_news.config import bootstrap, get_settings
from crypto_news.models import ArticleAnalysis, Briefing, FeedStatus, Link, RunReport, Topic
from crypto_news.storage.store import Store
from crypto_news.web.client import ApiClient, ApiError
from crypto_news.web.frame import SOURCE_URL

PRICES = {"BTC": (48, 50), "ETH": (10, 9), "PEPE": (4e-6, 3.9431e-6)}
APP = Path(__file__).parent.parent / "streamlit_app.py"


@cache
def web_server() -> TestClient:
    """Streamlit allows one server per process."""
    return TestClient(runpy.run_path(str(APP))["app"])


def open_page() -> AppTest:
    script = "from crypto_news.web.page import page\n\npage()"
    return AppTest.from_string(script, default_timeout=30).run()


@pytest.fixture(autouse=True)
def environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: Store,
    database_url: str,
    make_article: MakeArticle,
) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("AUTO_REFRESH", "false")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setenv("EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("QUESTIONS_PER_DAY", "2")
    get_settings.cache_clear()
    monkeypatch.setattr("crypto_news.api.service.Market", lambda: Market(binance(PRICES)))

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


def test_api_lists_and_searches_articles() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json()["last_run"]["new_articles"] == 2
        assert len(client.get("/articles").json()) == 2
        assert [a["id"] for a in client.get("/articles", params={"coin": "btc"}).json()] == ["a"]
        assert [a["id"] for a in client.get("/articles", params={"q": "ethereum"}).json()] == ["b"]
        assert client.get("/articles", params={"limit": 0}).status_code == 422


def test_api_loads_the_search_model_before_the_first_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = Event()

    class Embedder:
        def embed(self, texts: list[str]) -> None:
            loaded.set()
            raise OSError("no network")  # The API works without the model too.

    monkeypatch.setenv("EMBEDDINGS_ENABLED", "true")
    monkeypatch.setattr("crypto_news.api.service.LocalEmbedder", Embedder)
    with TestClient(app) as client:
        assert loaded.wait(10)
        assert client.get("/articles", params={"q": "ethereum"}).json()[0]["id"] == "b"


def test_api_serves_the_market() -> None:
    with TestClient(app) as client:
        assert [quote["symbol"] for quote in client.get("/market").json()] == [*PRICES]
        week = client.get("/market/coins/eth", params={"period": "week"}).json()
        assert (week["quote"]["price"], len(week["points"])) == (9, 3)
        assert client.get("/market/coins/eth", params={"period": "century"}).status_code == 422
        assert client.get("/market/coins/nope").status_code == 404


def test_api_answers_until_the_daily_limit() -> None:
    with TestClient(app) as client:
        codes = [client.post("/ask", json={"question": "Hi"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert client.post("/ask", json={"question": ""}).status_code == 422


def test_api_continues_a_conversation_up_to_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUESTIONS_PER_DAY", "10")
    monkeypatch.setenv("QUESTIONS_PER_CONVERSATION", "2")
    with TestClient(app) as client:
        first = client.post("/ask", json={"question": "Hi"}).json()
        body = {"question": "And?", "conversation_id": first["conversation_id"]}
        second = client.post("/ask", json=body)
        assert second.json()["conversation_id"] == first["conversation_id"]
        assert client.post("/ask", json=body).status_code == 429
        unknown = {"question": "Hi", "conversation_id": "00000000-0000-0000-0000-000000000000"}
        assert (
            client.post("/ask", json=unknown).json()["conversation_id"]
            != unknown["conversation_id"]
        )


def test_api_key_protects_only_the_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "secret")
    with TestClient(app) as client:
        assert client.get("/articles").status_code == 200
        assert client.post("/ask", json={"question": "Hi"}).status_code == 401
        headers = {"X-API-Key": "secret"}
        assert client.post("/ask", json={"question": "Hi"}, headers=headers).status_code == 200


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
    provider = infer_model("ollama:gemma4:31b")
    assert provider.model_name == "gemma4:31b"
    assert str(provider.base_url).rstrip("/") == expected


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Connects the web app's pages to the API without a network."""
    with TestClient(app) as http:
        client = ApiClient(http, retry_delays=())  # type: ignore[arg-type]
        monkeypatch.setattr("crypto_news.web.page.get_client", lambda: client)
        monkeypatch.setattr("crypto_news.web.routes.get_client", lambda: client)
        yield


def test_news_page_shows_articles_and_neutralises_their_markup(web: None) -> None:
    page = open_page()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert "BTC rose" in text
    assert r"Bitcoin \[rallies\]\(https\:\/\/evil\.test\) to \$90\,000" in text
    assert {m.label: m.value for m in page.metric} == {
        "Stories in 24 hours": "2",
        "Leaning bullish": "100%",
        "Most mentioned coin": "BTC",
        "Sources working": "1 of 2",
    }


def test_page_says_how_new_the_news_is_and_links_to_the_code(web: None) -> None:
    page = open_page()
    assert "News from 2 sources, updated 0 min ago" in [caption.value for caption in page.caption]
    assert f'href="{SOURCE_URL}"' in " ".join(element.proto.body for element in page.get("html"))
    footer = page.markdown[-1].value
    assert f"© 2025-{datetime.now(UTC).year} Marsid Mali" in footer
    assert f"[Source code]({SOURCE_URL})" in footer


def test_news_page_filters(web: None) -> None:
    page = open_page()
    next(box for box in page.selectbox if box.label == "Source").select("Decrypt").run()
    assert "##### 1 story" in [m.value for m in page.markdown]
    page.text_input[0].input("nothing like this").run()
    assert not page.exception
    assert page.info[0].value.startswith("Nothing found")
    page.text_input[0].input("").run()
    assert not page.info
    assert "##### 1 story" in [m.value for m in page.markdown]


def test_news_page_shows_the_briefing_and_every_source(
    web: None, store: Store, make_article: MakeArticle
) -> None:
    link = Link(title="T", url="https://news.test/x", source="Decrypt")
    briefing = Briefing(overview="A calm day.", topics=[Topic(title="A", text="B", links=[link])])
    store.save_run(
        RunReport(
            finished_at=datetime.now(UTC), new_articles=1, analysed=1, feeds=[], briefing=briefing
        )
    )
    store.add([make_article("c", source="The Block")])
    store._rows("UPDATE articles SET story_id = 'a' WHERE id IN ('a', 'c')")
    page = open_page()
    assert not page.exception
    text = " ".join(m.value for m in page.markdown)
    assert r"A calm day\." in text and "[Decrypt](<https://news.test/x>)" in text
    assert "2 sources" in text and "[The Block](<https://news.test/c>)" in text
    assert "##### 2 stories" in text


def test_page_shows_prices_and_logos_and_looks_up_a_coin(web: None) -> None:
    page = open_page()
    assert not page.exception
    [strip] = page.get("bidi_component")
    assert all(text in str(strip.proto) for text in ("$50.00", "4.17%", "$0.000003943"))
    assert 'src="logos/BTC"' in str(strip.proto).replace("\\", "")
    assert 'src="logos/BTC"' in " ".join(element.proto.body for element in page.get("html"))

    lookup = next(box for box in page.selectbox if box.label == "Look up a coin")
    assert lookup.options == [*PRICES]
    lookup.select("ETH").run()
    assert not page.exception
    assert "Highest in 24 hours" in " ".join(element.proto.body for element in page.get("html"))
    charts = len(page.get("vega_lite_chart"))
    assert charts

    page.segmented_control(key="chart-period").select("1 year").run()
    assert not page.exception
    facts = " ".join(element.proto.body for element in page.get("html"))
    assert "Highest in 1 year" in facts
    assert "<dt>Traded in 1 year</dt><dd>$1.4 billion</dd>" in facts
    assert len(page.get("vega_lite_chart")) == charts


def test_a_shared_link_shows_a_name_and_a_picture() -> None:
    client = web_server()
    html = client.get("/", headers={"X-Forwarded-Proto": "https", "Host": "news.test"}).text
    assert "<title>Crypto News Assistant</title>" in html
    assert '<meta property="og:title" content="Crypto News Assistant">' in html
    assert '<meta property="og:image" content="https://news.test/preview.png">' in html
    assert '<div id="root">' in html  # Streamlit's own page is still there.
    picture = client.get("/preview.png")
    assert picture.headers["content-type"] == "image/png"
    assert picture.content[16:24] == struct.pack(">II", 1200, 630)


def test_browsers_get_the_logos_from_the_web_app(web: None) -> None:
    client = web_server()
    logo = client.get("/logos/BTC")
    assert (logo.content, logo.headers["content-type"]) == (b"a logo", "image/png")
    assert logo.headers["cache-control"] == "public, max-age=86400"
    assert client.get("/logos/ETH").status_code == 404
    assert client.get("/logos/NOPE").status_code == 404


def test_other_sites_can_wake_the_app(web: None, monkeypatch: pytest.MonkeyPatch) -> None:
    client = web_server()
    ready = client.get("/wake")
    assert (ready.status_code, ready.headers["access-control-allow-origin"]) == (200, "*")

    asleep = api_client(lambda _: httpx.Response(502), retries=0)
    monkeypatch.setattr("crypto_news.web.routes.get_client", lambda: asleep)
    assert client.get("/wake").status_code == 503


def test_a_click_on_a_card_opens_its_coin(web: None, monkeypatch: pytest.MonkeyPatch) -> None:
    page = open_page()
    charts = len(page.get("vega_lite_chart"))
    page.session_state["coin"] = "PEPE"  # What the strip does with a click.
    page.run()
    assert not page.exception
    assert len(page.get("vega_lite_chart")) == charts + 1
    [strip] = page.get("bidi_component")
    assert "quote chosen" in str(strip.proto)

    page.button(key="close-chart").click().run()
    assert not page.exception
    assert len(page.get("vega_lite_chart")) == charts
    assert page.session_state["coin"] is None
    page.session_state["coin"] = "PEPE"
    page.run()

    offline = httpx.MockTransport(lambda _: httpx.Response(503))
    live = app.state.service.market
    monkeypatch.setattr(live, "_charts", {})
    monkeypatch.setattr(live, "_client", httpx.Client(transport=offline))
    page.run()
    assert not page.exception
    assert [error.value for error in page.error] == ["There is no chart of this coin right now."]


def test_page_works_without_prices(web: None, monkeypatch: pytest.MonkeyPatch) -> None:
    offline = httpx.MockTransport(lambda _: httpx.Response(503))
    monkeypatch.setattr(app.state.service, "market", Market(offline))
    page = open_page()
    assert not page.exception
    assert "##### 2 stories" in [m.value for m in page.markdown]
    assert not page.get("bidi_component")


def wait_for_answer(page: AppTest) -> None:
    while any(caption.value.startswith("Reading the news") for caption in page.caption):
        time.sleep(0.1)
        page.run()
    assert not page.exception


def new_chat_buttons(page: AppTest) -> list[Any]:
    return [button for button in page.button if button.label == "New chat"]


def test_the_assistant_answers_on_the_page_and_keeps_the_conversation(web: None) -> None:
    page = open_page()
    assert not new_chat_buttons(page)
    page.chat_input[0].set_value("What happened?").run()
    wait_for_answer(page)
    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    assert "Live prices from Binance." in [caption.value for caption in page.caption]
    page.chat_input[0].set_value("And then?").run()
    wait_for_answer(page)
    assert len(page.chat_message) == 4
    page.chat_input[0].set_value("One more?").run()
    wait_for_answer(page)
    assert page.error[0].value.startswith("Today's question limit")

    new_chat_buttons(page)[0].click().run()
    assert not page.chat_message and not new_chat_buttons(page)


def test_a_slow_answer_does_not_block_the_page(web: None, monkeypatch: pytest.MonkeyPatch) -> None:
    answered = Event()

    def think(self: ApiClient, question: str, conversation_id: UUID | None) -> None:
        answered.wait(20)

    monkeypatch.setattr(ApiClient, "ask", think)
    page = open_page()
    page.button_group(key="example").select("What were the biggest stories today?").run()
    assert not page.exception
    assert [m.name for m in page.chat_message] == ["user", "assistant"]
    assert page.chat_input[0].disabled
    new_chat_buttons(page)[0].click().run()
    assert not page.chat_message and not page.chat_input[0].disabled
    answered.set()


def test_the_assistant_is_disabled_without_a_model(
    web: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app.state.service.settings, "llm_model", None)
    page = open_page()
    assert not page.exception
    assert page.chat_input[0].disabled


def api_client(respond: Callable[[httpx.Request], httpx.Response], retries: int) -> ApiClient:
    http = httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond))
    return ApiClient(http, retry_delays=[0] * retries)


def test_pages_explain_an_unreachable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("crypto_news.web.page.get_client", lambda: api_client(refuse, retries=1))
    page = open_page()
    assert not page.exception
    assert page.error[0].value.startswith("The news service cannot be reached")
    assert "Marsid Mali" in page.markdown[-1].value


def test_reading_waits_for_a_host_that_is_waking_up() -> None:
    answers = iter(
        [httpx.Response(502), httpx.Response(503, text="<html>"), httpx.Response(200, json=[])]
    )
    assert api_client(lambda _: next(answers), retries=2).articles() == []


def test_a_question_is_never_sent_twice() -> None:
    requests: list[httpx.Request] = []

    def fail(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(502)

    with pytest.raises(ApiError):
        api_client(fail, retries=3).ask("Hi", None)
    assert len(requests) == 1
