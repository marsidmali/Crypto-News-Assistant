import httpx
import pytest
from conftest import binance

from crypto_news import market
from crypto_news.market import Market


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
    assert coins[0].logo.endswith("/BTC.png")


def test_the_top_coins_and_any_single_one_have_a_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market, "TOP_COINS", 1)
    live = Market(binance({"BTC": (48.0, 50.0), "ETH": (10.0, 9.0)}))
    assert [(quote.symbol, quote.day) for quote in live.top()] == [("BTC", [48, 50, 50])]
    eth = live.quote("eth")
    assert eth and (eth.price, eth.low, eth.high, eth.day) == (9, 9, 10, [10, 9, 9])
    assert live.quote("NOPE") is None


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

    assert [quote.day for quote in Market(httpx.MockTransport(respond)).top()] == [[50]]
