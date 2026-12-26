"""Downloads the history that the model learns from. Needs no key."""

import logging
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

from crypto_news.api.market import API_URL

logger = logging.getLogger(__name__)

FEAR_AND_GREED_URL = "https://api.alternative.me/fng/?limit=0"
START = pd.Timestamp("2017-08-01", tz="UTC")
INTERVAL = "4h"
CANDLES_PER_DAY = 6
CANDLE = pd.Timedelta(hours=4)

# Large coins of any year since 2017. Learning only from today's large coins would teach the model
# that coins never fail. Which of them are used at a time depends on their volume back then.
COINS = [
    "BTC",
    "ETH",
    "BNB",
    "XRP",
    "SOL",
    "ADA",
    "DOGE",
    "TRX",
    "LTC",
    "LINK",
    "BCH",
    "ETC",
    "XLM",
    "EOS",
    "NEO",
    "IOTA",
    "DASH",
    "ZEC",
    "XMR",
    "QTUM",
    "ICX",
    "ONT",
    "VET",
    "XTZ",
    "ATOM",
    "ALGO",
    "THETA",
    "MATIC",
    "DOT",
    "AVAX",
    "UNI",
    "AAVE",
    "FIL",
    "NEAR",
    "FTM",
    "SAND",
    "MANA",
    "AXS",
    "LUNA",
    "LUNC",
    "FTT",
    "SUSHI",
    "YFI",
    "CRV",
    "GALA",
    "APE",
    "OP",
    "ARB",
    "APT",
    "SUI",
    "PEPE",
    "SHIB",
    "WAVES",
    "ZIL",
    "KSM",
    "RUNE",
    "INJ",
    "TON",
    "HBAR",
    "ICP",
]


def fetch_candles(client: httpx.Client, coin: str, since: pd.Timestamp = START) -> pd.DataFrame:
    """All finished candles, indexed by the time they closed. Empty if there are none."""
    rows: list[list[float]] = []
    start = int(since.timestamp() * 1000)
    while True:
        parameters: dict[str, str | int] = {
            "symbol": f"{coin}USDT",
            "interval": INTERVAL,
            "startTime": start,
            "limit": 1000,
        }
        response = client.get(f"{API_URL}/klines", params=parameters)
        if response.status_code == 400:  # Binance does not know this coin.
            break
        response.raise_for_status()
        page = response.json()
        rows += page
        if len(page) < 1000:
            break
        start = page[-1][0] + 1
    table = pd.DataFrame(
        [[row[0], *map(float, row[1:5]), float(row[7])] for row in rows],
        columns=["time", "open", "high", "low", "close", "volume"],
    )
    table["time"] = pd.to_datetime(table["time"], unit="ms", utc=True) + CANDLE
    table = table[table["time"] <= pd.Timestamp.now("UTC")]
    return table.drop_duplicates("time").set_index("time").astype(float)


def split_restarts(coin: str, table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Give a coin that came back after a break a new name, as its old prices mean nothing then.

    Luna, for example, was worth nothing in May 2022, and returned as a new coin with the same name.
    """
    part = (table.index.to_series().diff() > pd.Timedelta(days=3)).cumsum()
    return {f"{coin}-{n + 1}" if n else coin: group for n, group in table.groupby(part)}


def fetch_all(client: httpx.Client | None = None) -> dict[str, pd.DataFrame]:
    """The candles of every coin that has any."""
    client = client or httpx.Client(timeout=30)
    with ThreadPoolExecutor(4) as pool:
        tables = pool.map(lambda coin: fetch_candles(client, coin), COINS)
    candles: dict[str, pd.DataFrame] = {}
    for coin, table in zip(COINS, tables, strict=True):
        candles |= split_restarts(coin, table)
    return candles


def fetch_fear_and_greed(client: httpx.Client | None = None) -> pd.Series:
    """The Fear & Greed Index by day, from 0 (fear) to 100 (greed)."""
    response = (client or httpx.Client(timeout=30)).get(FEAR_AND_GREED_URL)
    response.raise_for_status()
    days = response.json()["data"]
    index = pd.to_datetime([int(day["timestamp"]) for day in days], unit="s", utc=True)
    return pd.Series([float(day["value"]) for day in days], index=index).sort_index()
