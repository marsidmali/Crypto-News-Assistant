from datetime import UTC, datetime, timedelta

import httpx
import pytest
from conftest import binance

from crypto_news.api import market
from crypto_news.api.market import Market


def test_only_coins_are_listed_by_trading_volume() -> None:
    prices = {
        "BTC": (48.0, 50.0),
        "USDC": (1.0, 1.0002),
        "NVDAB": (140.0, 139.0),
        "SHIB": (0.1, 0.09),
        "EURI": (1.06, 1.07),
        "ONE": (1.0, 1.01),
    }
    coins = Market(binance(prices)).coins()
    assert [coin.symbol for coin in coins] == ["BTC", "SHIB", "ONE"]
    assert [round(coin.change_percent, 1) for coin in coins] == [4.2, -10.0, 1.0]


def test_the_top_coins_have_a_small_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market, "TOP_COINS", 1)
    live = Market(binance({"BTC": (48.0, 50.0), "ETH": (10.0, 9.0)}))
    assert [(quote.symbol, quote.day) for quote in live.top()] == [("BTC", [48, 50, 50])]


def test_any_coin_has_a_history_with_times() -> None:
    live = Market(binance({"BTC": (48.0, 50.0), "ETH": (10.0, 9.0)}))
    year = live.history("eth", "year")
    assert year and [point.price for point in year.points] == [10, 9, 9]
    assert year.points[1].time == datetime(1970, 1, 1, 0, 30, tzinfo=UTC)
    assert datetime.now(UTC) - year.points[-1].time < timedelta(minutes=1)
    assert (round(year.change_percent, 1), year.low, year.high) == (-10, 9, 11)
    assert year.volume == 1_400_000_001

    day = live.history("ETH", "day")
    # As Binance reports them for 24 hours.
    assert day and (day.low, day.high, day.volume) == (9, 10, 1_000_000)
    assert live.history("NOPE", "day") is None


def test_logos_are_kept_and_only_served_for_coins(monkeypatch: pytest.MonkeyPatch) -> None:
    now, requested = 0.0, []
    answers = binance({"BTC": (48.0, 50.0), "ETH": (10.0, 9.0)})

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path.rsplit("/", 1)[-1])
        return answers.handle_request(request)

    monkeypatch.setattr(market.time, "monotonic", lambda: now)
    live = Market(httpx.MockTransport(respond))
    for _ in range(2):
        assert live.logo("BTC") == (b"a logo", "image/png")
        assert live.logo("ETH") is None  # A web page came back instead of an image.
        assert live.logo("../../secret") is None
    assert requested == ["24hr", "BTC.png", "ETH.png"]
    now = market.LOGO_SECONDS + 1
    live.logo("BTC")
    assert requested[-1] == "BTC.png"


def test_visitors_share_the_prices_and_old_ones_disappear(monkeypatch: pytest.MonkeyPatch) -> None:
    now, requests, working = 0.0, 0, True
    answers = binance({"BTC": (48.0, 50.0)})

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return answers.handle_request(request) if working else httpx.Response(503)

    monkeypatch.setattr(market.time, "monotonic", lambda: now)
    live = Market(httpx.MockTransport(respond))
    for _ in range(3):
        assert len(live.top()) == 1
    assert requests == 2  # The prices and one chart.
    now, working = market.PRICE_SECONDS + 1, False
    assert len(live.top()) == 1
    now = market.MAX_AGE_SECONDS + 1
    assert live.top() == []


def test_a_missing_chart_does_not_hide_the_price() -> None:
    answers = binance({"BTC": (48.0, 50.0)})

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/klines"):
            raise httpx.ConnectTimeout("too slow")
        return answers.handle_request(request)

    live = Market(httpx.MockTransport(respond))
    assert [quote.day for quote in live.top()] == [[50]]
    assert live.history("BTC", "day") is None
