"""Live prices, charts and logos of the coins that Binance trades. Needs no key."""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from threading import Lock
from typing import Literal, NamedTuple

import httpx
from pydantic import BaseModel, TypeAdapter

logger = logging.getLogger(__name__)

# Binance's address for public market data.
API_URL = "https://data-api.binance.vision/api/v3"
LOGO_URL = "https://bin.bnbstatic.com/static/assets/logos/{}.png"

TOP_COINS = 40
PARALLEL_CHARTS = 20
PRICE_SECONDS = 50  # Less than the minute after which the page asks again.
CHART_SECONDS = 300
LOGO_SECONDS = 24 * 3600
LOGO_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_AGE_SECONDS = 3600

# Binance also trades stocks as tokens. Their symbols end in B, like those of these coins.
_COINS_ENDING_IN_B = {"ARB", "BB", "BNB", "CKB", "DGB", "SHIB", "TRB", "YB"}

Period = Literal["day", "week", "month", "year"]

# The length and the number of Binance's candles in each chart.
_SMALL_CHART = ("30m", 48)
_CHARTS: dict[Period, tuple[str, int]] = {
    "day": ("5m", 288),
    "week": ("1h", 168),
    "month": ("4h", 180),
    "year": ("1d", 365),
}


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
    price: float
    change_percent: float
    low: float
    high: float
    volume: float
    day: list[float] = []


class Point(BaseModel):
    time: datetime
    price: float


class History(BaseModel):
    """A coin's price over a period, up to now."""

    quote: Quote
    change_percent: float
    low: float
    high: float
    volume: float
    points: list[Point]


class Logo(NamedTuple):
    content: bytes
    media_type: str


class _Candle(NamedTuple):
    time: datetime
    open: float
    high: float
    low: float
    volume: float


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
        price=ticker.lastPrice,
        change_percent=100 * (ticker.lastPrice / ticker.openPrice - 1),
        low=ticker.lowPrice,
        high=ticker.highPrice,
        volume=ticker.quoteVolume,
    )


def format_price(price: float) -> str:
    if price >= 1000:
        return f"${price:,.0f}"
    return f"${price:.2f}" if price >= 1 else f"${Decimal(f'{price:.4g}'):f}"


def format_volume(dollars: float) -> str:
    for size, name in ((1e9, "billion"), (1e6, "million")):
        if dollars >= size:
            return f"${dollars / size:,.1f} {name}"
    return f"${dollars:,.0f}"


class Market:
    """Quotes that all visitors share, so that their number does not matter to Binance."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(timeout=15, transport=transport)
        self._lock = Lock()
        self._quotes: dict[str, Quote] = {}
        self._tried_at = self._updated_at = float("-inf")
        self._charts: dict[tuple[str, str], tuple[float, list[_Candle]]] = {}
        self._logos: dict[str, tuple[float, Logo | None]] = {}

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
        """The most traded coins, with small charts."""
        quotes = self.coins()[:TOP_COINS]
        with ThreadPoolExecutor(PARALLEL_CHARTS) as pool:
            charts = list(
                pool.map(lambda quote: self._candles(quote.symbol, *_SMALL_CHART), quotes)
            )
        return [
            quote.model_copy(update={"day": [*(candle.open for candle in chart), quote.price]})
            for quote, chart in zip(quotes, charts, strict=True)
        ]

    def history(self, symbol: str, period: Period) -> History | None:
        """None if there is no current price or chart of this coin."""
        quote = next((coin for coin in self.coins() if coin.symbol == symbol.upper()), None)
        candles = self._candles(quote.symbol, *_CHARTS[period]) if quote else []
        if not quote or not candles:
            return None
        now = Point(time=datetime.now(UTC), price=quote.price)
        history = History(
            quote=quote,
            change_percent=100 * (quote.price / candles[0].open - 1),
            low=min(quote.price, *(candle.low for candle in candles)),
            high=max(quote.price, *(candle.high for candle in candles)),
            volume=sum(candle.volume for candle in candles),
            points=[*(Point(time=candle.time, price=candle.open) for candle in candles), now],
        )
        if period == "day":  # The same numbers as in the list of coins.
            history.change_percent = quote.change_percent
            history.low, history.high, history.volume = quote.low, quote.high, quote.volume
        return history

    def logo(self, symbol: str) -> Logo | None:
        """None if this is not one of the coins, or if it has no logo."""
        if symbol not in {coin.symbol for coin in self.coins()}:
            return None
        expires_at, logo = self._logos.get(symbol, (float("-inf"), None))
        if time.monotonic() < expires_at:
            return logo
        try:
            response = self._client.get(LOGO_URL.format(symbol))
            response.raise_for_status()
            media_type = response.headers.get("content-type", "")
            if media_type not in LOGO_TYPES:
                raise ValueError(f"unexpected type {media_type!r}")
            logo, lifetime = Logo(response.content, media_type), LOGO_SECONDS
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("No logo for %s: %s", symbol, error)
            lifetime = CHART_SECONDS  # Keep an older logo, and try again soon.
        self._logos[symbol] = (time.monotonic() + lifetime, logo)
        return logo

    def _fetch_quotes(self) -> dict[str, Quote]:
        parameters = {"type": "MINI", "symbolStatus": "TRADING"}
        response = self._client.get(f"{API_URL}/ticker/24hr", params=parameters)
        response.raise_for_status()
        tickers = _TICKERS.validate_json(response.content)
        quotes = [quote for ticker in tickers if (quote := _to_quote(ticker))]
        quotes.sort(key=lambda quote: quote.volume, reverse=True)
        return {quote.symbol: quote for quote in quotes}

    def _candles(self, symbol: str, interval: str, count: int) -> list[_Candle]:
        """The latest candles, oldest first. Empty if they are unavailable."""
        fetched_at, candles = self._charts.get((symbol, interval), (float("-inf"), []))
        if time.monotonic() - fetched_at < CHART_SECONDS:
            return candles
        parameters: dict[str, str | int] = {
            "symbol": f"{symbol}USDT",
            "interval": interval,
            "limit": count,
        }
        try:
            response = self._client.get(f"{API_URL}/klines", params=parameters)
            response.raise_for_status()
            candles = [
                _Candle(
                    time=datetime.fromtimestamp(row[0] / 1000, UTC),
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    volume=float(row[7]),  # In dollars. The one before it is in coins.
                )
                for row in response.json()
            ]
        except (httpx.HTTPError, ValueError) as error:
            logger.warning("No chart for %s: %s", symbol, error)
        self._charts[symbol, interval] = (time.monotonic(), candles)
        return candles
