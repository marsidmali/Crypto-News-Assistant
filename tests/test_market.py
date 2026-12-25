import httpx
import pytest
from conftest import binance

from crypto_news import market
from crypto_news.market import Market, fetch_coins
from crypto_news.models import Coin
from crypto_news.store import Store


def coins(*symbols: str) -> list[Coin]:
    return [Coin(symbol=symbol, name=symbol, icon="") for symbol in symbols]


def test_quotes_follow_the_ranking_and_skip_stable_and_unknown_coins() -> None:
    prices = {"BTC": [100, 90, 110], "ETH": [10, 9], "USDC": [1, 1]}
    quotes = Market(binance(prices)).quotes(coins("BTC", "USDC", "LEO", "ETH"))
    assert [quote.coin.symbol for quote in quotes] == ["BTC", "ETH"]
    assert quotes[0].price == 110
    assert [round(quote.change_percent) for quote in quotes] == [10, -10]


def test_the_last_prices_of_a_delisted_coin_are_not_shown() -> None:
    assert Market(binance({"XMR": [118, 119]}, age_hours=3)).quotes(coins("XMR")) == []


def test_prices_are_shared_for_a_minute_and_survive_a_short_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now, requests, working = 0.0, 0, True
    answers = binance({"BTC": [1, 2]})

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return answers.handler(request) if working else httpx.Response(503)  # type: ignore[return-value]

    monkeypatch.setattr(market.time, "monotonic", lambda: now)
    live = Market(httpx.MockTransport(respond))
    assert len(live.quotes(coins("BTC"))) == len(live.quotes(coins("BTC"))) == 1
    assert requests == 1
    now, working = 61, False
    assert len(live.quotes(coins("BTC"))) == 1
    assert requests == 2
    now = market.MAX_AGE_SECONDS + 1
    assert live.quotes(coins("BTC")) == []


def test_the_largest_coin_of_a_symbol_counts(store: Store) -> None:
    items = [
        {"symbol": "btc", "name": "Bitcoin", "image": "https://icons.test/large/1.png"},
        {"symbol": "btc", "name": "Copy", "image": "https://icons.test/large/2.png"},
        {"symbol": "bad", "name": "Bad", "image": "javascript:alert(1)"},
        {"symbol": "币安", "name": "Not a ticker", "image": "https://icons.test/large/3.png"},
    ]
    found = fetch_coins(httpx.MockTransport(lambda _: httpx.Response(200, json=items)))
    assert found == [Coin(symbol="BTC", name="Bitcoin", icon="https://icons.test/small/1.png")]
    store.save_coins(coins("ETH", "SOL"))
    store.save_coins(found)
    assert store.coins() == found
