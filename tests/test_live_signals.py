import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from crypto_news.models import Article
from crypto_news.signals.evaluation import COST
from crypto_news.signals.live import (
    Signal,
    SignalBook,
    describe,
    largest_coins,
    open_signal,
    recent_news,
    settle,
    track_record,
    update_book,
)

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
LARGEST = ["BTC", "ETH", "USDT", "WBTC", "NEW", "SOL"]


def make_candles(count: int = 960, step: float = 0.002) -> pd.DataFrame:
    """A price that rises by the same part every candle, with some movement around it."""
    index = pd.date_range(end=NOW, periods=count, freq="4h")
    close = pd.Series([100 * (1 + step) ** n * (1.004 if n % 2 else 1) for n in range(count)])
    table = pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998})
    return table.assign(close=close, volume=1e6).set_index(index)


def make_client(known: dict[str, pd.DataFrame]) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.coingecko.com":
            return httpx.Response(200, json=[{"symbol": coin.lower()} for coin in LARGEST])
        candles = known.get(request.url.params["symbol"].removesuffix("USDT"))
        if candles is None:
            return httpx.Response(400, json={"code": -1121})
        start = pd.Timestamp(int(request.url.params["startTime"]), unit="ms", tz="UTC")
        opened = candles.index - pd.Timedelta(hours=4)
        rows = [
            [int(t.timestamp() * 1000), *map(str, row[:4]), "0", 0, str(row[4])]
            for t, row in zip(opened, candles.to_numpy(), strict=True)
            if t >= start
        ]
        return httpx.Response(200, json=rows[:1000])

    return httpx.Client(transport=httpx.MockTransport(answer))


def make_article(number: int, **changes: Any) -> Article:
    values: dict[str, Any] = {
        "id": str(number),
        "url": f"https://example.com/{number}",
        "title": f"Title {number}",
        "source": "Example",
        "published_at": NOW - timedelta(hours=number),
        "excerpt": "",
        "summary": f"Summary {number}",
        "sentiment": "bearish",
        "coins": ["SOL"],
    }
    return Article(**{**values, **changes})


def make_model(seen: list[str], **changes: Any) -> FunctionModel:
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(str(messages[0]))
        decision = {
            "next_day": "none",
            "next_3_days": "short",
            "next_7_days": "long",
            "confidence": "low",
            "reasoning": "A security problem was reported.",
            "news": "contradicts",
            "articles": [1, 9, 1],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision | changes)])

    return FunctionModel(answer)


@pytest.fixture
def signal() -> Signal:
    return Signal(
        coin="SOL",
        days=1,
        maker="ai",
        side="long",
        made_at=NOW - timedelta(days=1),
        entry=100,
        target=110,
        stop=95,
        ends_at=NOW,
    )


def after(signal: Signal, *candles: tuple[float, float, float]) -> pd.DataFrame:
    """Candles of (high, low, close) that follow the signal."""
    index = pd.date_range(signal.made_at, periods=len(candles) + 1, freq="4h")
    rows = [(1000.0, 1.0, 100.0), *candles]  # The one before the signal must not count.
    return pd.DataFrame(rows, index=index, columns=["high", "low", "close"])


@pytest.mark.parametrize(
    ("candles", "ended_by", "gain"),
    [
        ([(105, 99, 104), (111, 103, 108), (108, 90, 91)], "target", 10),
        ([(105, 99, 104), (106, 94, 105), (120, 99, 120)], "stop", -5),
        ([(111, 94, 100)], "stop", -5),
        ([(104, 99, 103)] * 6, "time", 3),
    ],
)
def test_a_signal_ends_at_the_price_reached_first(
    signal: Signal, candles: list[tuple[float, float, float]], ended_by: str, gain: float
) -> None:
    settled = settle(signal, after(signal, *candles), NOW)
    assert settled.ended_by == ended_by
    assert settled.gain_percent == pytest.approx(gain - 100 * COST)


def test_a_short_signal_wins_when_the_price_falls(signal: Signal) -> None:
    short = signal.model_copy(update={"side": "short", "target": 90, "stop": 105})
    assert settle(short, after(short, (101, 89, 92)), NOW).gain_percent == pytest.approx(9.75)
    assert settle(short, after(short, (106, 99, 101)), NOW).gain_percent == pytest.approx(-5.25)


def test_a_signal_stays_open_until_its_time_is_over(signal: Signal) -> None:
    before_the_end = NOW - timedelta(hours=8)
    assert settle(signal, after(signal, (104, 99, 103)), before_the_end) == signal


def test_target_is_twice_as_far_as_the_stop() -> None:
    candles = make_candles()
    long = open_signal("SOL", 3, "rule", "long", candles)
    short = open_signal("SOL", 3, "rule", "short", candles)
    assert long and short
    assert long.stop < long.entry < long.target
    assert short.target < short.entry < short.stop
    assert long.target - long.entry == pytest.approx(2 * (long.entry - long.stop))
    assert long.ends_at - long.made_at == timedelta(days=3)
    assert open_signal("SOL", 3, "rule", "none", candles) is None


def test_the_largest_coins_come_without_copies_and_have_a_fallback() -> None:
    assert largest_coins(make_client({})) == ["BTC", "ETH", "USDT", "NEW", "SOL"]
    broken = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429)))
    assert largest_coins(broken)[:2] == ["BTC", "ETH"]


def test_news_is_recent_about_the_coin_and_has_each_story_once() -> None:
    articles = [
        make_article(3),
        make_article(1, story_id="a"),
        make_article(2, story_id="a"),
        make_article(4, coins=["BTC"]),
        make_article(60),
    ]
    assert [article.id for article in recent_news("SOL", articles, NOW)] == ["1", "3"]


def test_the_ai_sees_the_indicators_the_rule_and_the_news() -> None:
    text = describe("SOL", make_candles(), "long", [make_article(1)])
    for part in ("Coin: SOL", "RSI (14): ", "The tested rule says: long", "[1] Title 1 (bearish)"):
        assert part in text
    assert "nan" not in text


def test_an_update_makes_signals_and_later_checks_them() -> None:
    dollar = make_candles(step=0).assign(open=1.0, high=1.001, low=0.999, close=1.0)
    known = {"BTC": make_candles(), "ETH": make_candles(step=-0.002), "SOL": make_candles()}
    client = make_client({**known, "USDT": dollar, "NEW": make_candles(300)})
    seen: list[str] = []
    model = make_model(seen)

    book = asyncio.run(update_book(None, [make_article(1)], model, client, NOW))

    assert [view.coin for view in book.views] == ["BTC", "ETH", "SOL"]
    sol = book.views[-1]
    assert sol.rule == {1: "long", 3: "long", 7: "long"}
    assert sol.ai == {1: "none", 3: "short", 7: "long"}
    assert [link.url for link in sol.links] == ["https://example.com/1"]
    assert (sol.news, book.views[0].news) == ("contradicts", "says nothing")
    assert book.views[1].rule[1] == "short"
    assert len([s for s in book.signals if s.maker == "rule"]) == 9
    assert len([s for s in book.signals if s.maker == "ai"]) == 6

    # Nothing has ended yet, so a second update adds nothing.
    again = asyncio.run(update_book(book, [], model, client, NOW))
    assert again.signals == book.signals

    restored = SignalBook.model_validate_json(book.model_dump_json())
    assert restored == book


def test_the_rule_still_works_when_the_ai_fails() -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise UnexpectedModelBehavior("broken")

    client = make_client({"BTC": make_candles()})
    book = asyncio.run(update_book(None, [], FunctionModel(fail), client, NOW))
    assert {signal.maker for signal in book.signals} == {"rule"}
    assert book.views[0].reasoning is None


def test_the_track_record_counts_finished_signals_only(signal: Signal) -> None:
    won = signal.model_copy(update={"gain_percent": 4.0, "closed_at": NOW})
    lost = signal.model_copy(update={"gain_percent": -2.0, "closed_at": NOW})
    rule, ai = track_record(SignalBook(updated_at=NOW, signals=[won, lost, signal]))
    assert (rule.finished, rule.won, rule.average_percent) == (0, 0, 0)
    assert (ai.finished, ai.won, ai.average_percent) == (2, 1, 1.0)
