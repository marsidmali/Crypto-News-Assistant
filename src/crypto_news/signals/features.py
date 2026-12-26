"""Turns prices into the numbers that the model sees, and into the answers it learns.

Every input uses only candles that had closed by then. Prices are relative, so that the numbers mean
the same for every coin and every year.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from crypto_news.signals.data import CANDLES_PER_DAY

DAY = CANDLES_PER_DAY
UNIVERSE_SIZE = 20
MIN_HISTORY = 200 * DAY
MAX_DISTANCE = 0.5

INDICATORS = [
    "return_4h",
    "return_1d",
    "return_7d",
    "return_30d",
    "to_ema_20",
    "to_ema_50",
    "to_ema_200",
    "macd",
    "rsi_14",
    "rsi_14d",
    "atr",
    "volatility_7d",
    "volatility_30d",
    "volume_1d",
    "to_high_20d",
    "to_low_20d",
]
MARKET = ["btc_return_1d", "btc_return_7d", "btc_to_ema_200", "coins_rising", "hour", "weekday"]
MOOD = ["fear_and_greed", "fear_and_greed_change"]


def _ema(values: pd.Series, length: int) -> pd.Series:
    return values.ewm(span=length, min_periods=length, adjust=False).mean()


def _rsi(close: pd.Series, length: int) -> pd.Series:
    change = close.diff()
    smooth = {"alpha": 1 / length, "min_periods": length, "adjust": False}
    up = change.clip(lower=0).ewm(**smooth).mean()
    down = -change.clip(upper=0).ewm(**smooth).mean()
    return 100 * up / (up + down)


def indicators(candles: pd.DataFrame) -> pd.DataFrame:
    """The technical indicators of one coin."""
    close, high, low, volume = (candles[name] for name in ("close", "high", "low", "volume"))
    change = close.pct_change()
    previous = close.shift()
    true_range = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1)
    macd = _ema(close, 12) - _ema(close, 26)
    return pd.DataFrame(
        {
            "return_4h": change,
            "return_1d": close.pct_change(DAY),
            "return_7d": close.pct_change(7 * DAY),
            "return_30d": close.pct_change(30 * DAY),
            "to_ema_20": close / _ema(close, 20) - 1,
            "to_ema_50": close / _ema(close, 50) - 1,
            "to_ema_200": close / _ema(close, 200) - 1,
            "macd": (macd - _ema(macd, 9)) / close,
            "rsi_14": _rsi(close, 14),
            "rsi_14d": _rsi(close, 14 * DAY),
            "atr": true_range.max(axis=1).rolling(14).mean() / close,
            "volatility_7d": change.rolling(7 * DAY).std(),
            "volatility_30d": change.rolling(30 * DAY).std(),
            "volume_1d": volume.rolling(DAY).mean() / volume.rolling(30 * DAY).mean(),
            "to_high_20d": close / high.rolling(20 * DAY).max() - 1,
            "to_low_20d": close / low.rolling(20 * DAY).min() - 1,
        }
    )


def outcomes(candles: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """What a trade opened after each candle would have brought within `horizon` candles.

    The target and the stop are equally far away: as far as the price usually moves in that time.
    `result` is 1 if the upper one was reached first, -1 for the lower one and 0 for neither. If one
    candle touches both, nobody knows which came first, so both a long and a short trade lose.
    """
    size = len(candles)
    values = {name: candles[name].to_numpy() for name in ("open", "high", "low", "close")}
    move = candles["close"].pct_change().rolling(30 * DAY).std() * np.sqrt(horizon)
    move = move.clip(upper=MAX_DISTANCE)
    table = pd.DataFrame(
        {"distance": move, "result": np.nan, "bars": np.nan, "long": np.nan, "short": np.nan},
        index=candles.index,
    )
    count = size - horizon
    if count <= 0:
        return table
    entry = values["open"][1 : count + 1]
    distance = move.to_numpy()[:count]
    upper, lower = entry * (1 + distance), entry * (1 - distance)

    def first(touched: NDArray[np.bool_]) -> NDArray[np.int64]:
        """The candle that touched the price first, or `horizon` if none did."""
        return np.where(touched.any(axis=1), touched.argmax(axis=1), horizon)

    highs = sliding_window_view(values["high"][1:], horizon)[:count]
    lows = sliding_window_view(values["low"][1:], horizon)[:count]
    up, down = first(highs >= upper[:, None]), first(lows <= lower[:, None])
    last = values["close"][horizon : horizon + count] / entry - 1

    both = (up == down) & (up < horizon)
    result = np.where(up < down, 1, np.where(down < up, -1, 0))
    gain = np.where(up < down, distance, np.where(down < up, -distance, last))
    known = ~np.isnan(distance)
    rows = table.index[:count][known]
    table.loc[rows, "result"] = result[known]
    table.loc[rows, "bars"] = np.minimum(np.minimum(up, down) + 1, horizon)[known]
    table.loc[rows, "long"] = np.where(both, -distance, gain)[known]
    table.loc[rows, "short"] = np.where(both, -distance, -gain)[known]
    return table


def build_inputs(candles: Mapping[str, pd.DataFrame], mood: pd.Series) -> pd.DataFrame:
    """The inputs of all coins, for the times at which they were among the most traded ones."""
    volume = pd.DataFrame(
        {coin: c["volume"].rolling(30 * DAY).mean() for coin, c in candles.items()}
    )
    old_enough = pd.DataFrame(
        {coin: pd.Series(np.arange(len(c)) >= MIN_HISTORY, c.index) for coin, c in candles.items()}
    )
    old_enough = old_enough.reindex_like(volume).astype("boolean").fillna(False).astype(bool)
    place = volume.where(old_enough).rank(axis=1, ascending=False)
    tables = {coin: indicators(c) for coin, c in candles.items()}
    rising = pd.DataFrame({coin: t["to_ema_200"] for coin, t in tables.items()})
    coins_rising = (rising > 0).sum(axis=1) / rising.notna().sum(axis=1)

    # The index of a day is published during that day, so it is only used from the next day on.
    daily = pd.DataFrame({"fear_and_greed": mood, "fear_and_greed_change": mood.diff(7)})
    daily.index = daily.index + pd.Timedelta(days=1)

    parts = []
    for coin, table in tables.items():
        part = table[place[coin].reindex(table.index) <= UNIVERSE_SIZE].copy()
        part["btc_return_1d"] = tables["BTC"]["return_1d"].reindex(part.index)
        part["btc_return_7d"] = tables["BTC"]["return_7d"].reindex(part.index)
        part["btc_to_ema_200"] = tables["BTC"]["to_ema_200"].reindex(part.index)
        part["coins_rising"] = coins_rising.reindex(part.index)
        part["hour"], part["weekday"] = part.index.hour, part.index.day_of_week
        part = part.join(daily.reindex(part.index, method="ffill"))
        part.insert(0, "coin", coin)
        parts.append(part)
    return pd.concat(parts).rename_axis("time").reset_index().sort_values(["time", "coin"])
