"""Market data: the largest coins from CoinGecko, and their live prices from Binance."""

import logging
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import httpx
from pydantic import BaseModel

from crypto_news.models import Coin

logger = logging.getLogger(__name__)

RANKING_URL = "https://api.coingecko.com/api/v3/coins/markets"
# Binance's address for public market data. It needs no key.
PRICES_URL = "https://data-api.binance.vision/api/v3/klines"

QUOTES = 8
CANDIDATES = 20
CACHE_SECONDS = 60
MAX_AGE_SECONDS = 2 * 3600
DEFAULT_COINS = [
    Coin(symbol=symbol, name=name, icon="")
    for symbol, name in (
        ("BTC", "Bitcoin"),
        ("ETH", "Ethereum"),
        ("BNB", "BNB"),
        ("XRP", "XRP"),
        ("SOL", "Solana"),
        ("TRX", "TRON"),
        ("DOGE", "Dogecoin"),
        ("ADA", "Cardano"),
    )
]


class Quote(BaseModel):
    coin: Coin
    price: float
    change_percent: float
    day: list[float]


def fetch_coins(transport: httpx.BaseTransport | None = None) -> list[Coin]:
    """The largest coins by market capitalisation, with their icons."""
    parameters: dict[str, str | int] = {
        "vs_currency": "usd",
        "order": "market_cap_desc",
        "per_page": 250,
    }
    with httpx.Client(timeout=20, transport=transport) as client:
        response = client.get(RANKING_URL, params=parameters)
    response.raise_for_status()
    coins: dict[str, Coin] = {}
    for item in response.json():
        symbol, icon = str(item["symbol"]).upper(), str(item["image"])
        if re.fullmatch(r"[A-Z0-9]{1,10}", symbol) and icon.startswith("https://"):
            icon = icon.replace("/large/", "/small/")
            # Of several coins with the same symbol, the largest is meant.
            coins.setdefault(symbol, Coin(symbol=symbol, name=item["name"], icon=icon))
    return list(coins.values())


def _is_stable(coin: Coin) -> bool:
    return "USD" in coin.symbol or "EUR" in coin.symbol or coin.symbol == "DAI"


def _quote(client: httpx.Client, coin: Coin) -> Quote | None:
    """The price now and over 24 hours. None if Binance does not trade the coin any more."""
    parameters: dict[str, str | int] = {
        "symbol": f"{coin.symbol}USDT",
        "interval": "30m",
        "limit": 48,
    }
    response = client.get(PRICES_URL, params=parameters)
    if response.status_code == httpx.codes.BAD_REQUEST:
        return None
    response.raise_for_status()
    candles = response.json()
    # Binance still answers for coins that it delisted, with their last prices.
    if not candles or time.time() - candles[-1][0] / 1000 > MAX_AGE_SECONDS:
        return None
    first, day = float(candles[0][1]), [float(candle[4]) for candle in candles]
    return Quote(coin=coin, price=day[-1], change_percent=100 * (day[-1] / first - 1), day=day)


class Market:
    """Live quotes of the largest coins, shared by all visitors for a minute."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport
        self._lock = Lock()
        self._quotes: list[Quote] = []
        self._tried_at = self._updated_at = float("-inf")

    def quotes(self, coins: Sequence[Coin]) -> list[Quote]:
        """Empty if no current prices are available."""
        with self._lock:
            now = time.monotonic()
            if now - self._tried_at >= CACHE_SECONDS:
                self._tried_at = now
                try:
                    self._quotes = self._fetch(coins or DEFAULT_COINS)
                    self._updated_at = now
                except (httpx.HTTPError, ValueError) as error:
                    logger.warning("No market prices: %s", error)
            return self._quotes if now - self._updated_at < MAX_AGE_SECONDS else []

    def _fetch(self, coins: Sequence[Coin]) -> list[Quote]:
        candidates = [coin for coin in coins if not _is_stable(coin)][:CANDIDATES]
        with (
            httpx.Client(timeout=10, transport=self._transport) as client,
            ThreadPoolExecutor(8) as pool,
        ):
            quotes = list(pool.map(lambda coin: _quote(client, coin), candidates))
        return [quote for quote in quotes if quote][:QUOTES]
