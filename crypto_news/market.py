"""Live prices, charts and logos of the coins that Binance trades. Needs no key."""

import logging
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import httpx
from pydantic import BaseModel, TypeAdapter

logger = logging.getLogger(__name__)

# Binance's address for public market data.
API_URL = "https://data-api.binance.vision/api/v3"
LOGO_URL = "https://bin.bnbstatic.com/static/assets/logos/{}.png"

TOP_COINS = 40
PRICE_SECONDS = 50  # Less than the minute after which the page asks again.
CHART_SECONDS = 600
MAX_AGE_SECONDS = 3600

# Binance also trades stocks as tokens. Their symbols end in B, like those of these coins.
_COINS_ENDING_IN_B = {"ARB", "BB", "BNB", "CKB", "DGB", "SHIB", "TRB", "YB"}


class _Ticker(BaseModel):
    symbol: str
    openPrice: float
    highPrice: float
    lowPrice: float
    lastPrice: float
    quoteVolume: float


_TICKERS = TypeAdapter(list[_Ticker])


class Quote(BaseModel):
    symbol: str
    logo: str
    price: float
    change_percent: float
    low: float
    high: float
    volume: float
    day: list[float] = []


def _to_quote(ticker: _Ticker) -> Quote | None:
    """None if this is not a coin traded against the dollar."""
    symbol, prices = ticker.symbol.removesuffix("USDT"), (ticker.openPrice, ticker.lowPrice)
    if symbol == ticker.symbol or not re.fullmatch(r"[A-Z0-9]+", symbol) or min(prices) <= 0:
        return None
    stable = abs(ticker.lastPrice - 1) < 0.02 and ticker.highPrice / ticker.lowPrice < 1.01
    stock = symbol.endswith("B") and symbol not in _COINS_ENDING_IN_B
    if stable or stock or symbol.startswith("EUR"):
        return None
    return Quote(
        symbol=symbol,
        logo=LOGO_URL.format(symbol),
        price=ticker.lastPrice,
        change_percent=100 * (ticker.lastPrice / ticker.openPrice - 1),
        low=ticker.lowPrice,
        high=ticker.highPrice,
        volume=ticker.quoteVolume,
    )


class Market:
    """Quotes that all visitors share, so that their number does not matter to Binance."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(timeout=15, transport=transport)
        self._lock = Lock()
        self._quotes: dict[str, Quote] = {}
        self._tried_at = self._updated_at = float("-inf")
        self._charts: dict[str, tuple[float, list[float]]] = {}

    def coins(self) -> list[Quote]:
        """All coins, by trading volume over 24 hours. Empty if there are no current prices."""
        with self._lock:
            now = time.monotonic()
            if now - self._tried_at >= PRICE_SECONDS:
                self._tried_at = now
                try:
                    self._quotes = self._fetch_quotes()
                    self._updated_at = now
                except (httpx.HTTPError, ValueError) as error:
                    logger.warning("No market prices: %s", error)
            current = now - self._updated_at < MAX_AGE_SECONDS
            return list(self._quotes.values()) if current else []

    def top(self) -> list[Quote]:
        """The most traded coins, with their charts."""
        return self._with_charts(self.coins()[:TOP_COINS])

    def quote(self, symbol: str) -> Quote | None:
        """One coin with its chart."""
        found = [quote for quote in self.coins() if quote.symbol == symbol.upper()]
        return self._with_charts(found)[0] if found else None

    def _fetch_quotes(self) -> dict[str, Quote]:
        parameters = {"type": "MINI", "symbolStatus": "TRADING"}
        response = self._client.get(f"{API_URL}/ticker/24hr", params=parameters)
        response.raise_for_status()
        tickers = _TICKERS.validate_json(response.content)
        quotes = [quote for ticker in tickers if (quote := _to_quote(ticker))]
        quotes.sort(key=lambda quote: quote.volume, reverse=True)
        return {quote.symbol: quote for quote in quotes}

    def _with_charts(self, quotes: Sequence[Quote]) -> list[Quote]:
        with ThreadPoolExecutor(8) as pool:
            charts = list(pool.map(lambda quote: self._chart(quote.symbol), quotes))
        return [
            quote.model_copy(update={"day": [*chart, quote.price]})
            for quote, chart in zip(quotes, charts, strict=True)
        ]

    def _chart(self, symbol: str) -> list[float]:
        """The prices of the last 24 hours, half an hour apart. Empty if they are unavailable."""
        fetched_at, chart = self._charts.get(symbol, (float("-inf"), []))
        if time.monotonic() - fetched_at < CHART_SECONDS:
            return chart
        parameters: dict[str, str | int] = {
            "symbol": f"{symbol}USDT",
            "interval": "30m",
            "limit": 48,
        }
        try:
            response = self._client.get(f"{API_URL}/klines", params=parameters)
            response.raise_for_status()
            chart = [float(candle[1]) for candle in response.json()]
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("No chart for %s: %s", symbol, error)
        self._charts[symbol] = (time.monotonic(), chart)
        return chart
