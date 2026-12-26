"""Trading rules made of common technical indicators. 1 means long, -1 short and 0 no trade."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def _side(long: pd.Series, short: pd.Series) -> pd.Series:
    return pd.Series(np.where(long, 1, np.where(short, -1, 0)), index=long.index)


def trend(table: pd.DataFrame) -> pd.Series:
    """Above or below both the average of about a week and the one of about a month."""
    return _side(
        (table["to_ema_50"] > 0) & (table["to_ema_200"] > 0),
        (table["to_ema_50"] < 0) & (table["to_ema_200"] < 0),
    )


def momentum(table: pd.DataFrame) -> pd.Series:
    """Has risen or fallen over the last week and also over the last month."""
    return _side(
        (table["return_7d"] > 0) & (table["return_30d"] > 0),
        (table["return_7d"] < 0) & (table["return_30d"] < 0),
    )


def macd(table: pd.DataFrame) -> pd.Series:
    """MACD above or below its signal line, in the direction of the last month."""
    return _side(
        (table["macd"] > 0) & (table["to_ema_200"] > 0),
        (table["macd"] < 0) & (table["to_ema_200"] < 0),
    )


def breakout(table: pd.DataFrame) -> pd.Series:
    """At the resistance or the support: within 1% of the highest or lowest price of 20 days."""
    return _side(table["to_high_20d"] > -0.01, table["to_low_20d"] < 0.01)


def reversal(table: pd.DataFrame) -> pd.Series:
    """Fallen or risen so fast, by the RSI, that a move back is expected."""
    return _side(table["rsi_14"] < 30, table["rsi_14"] > 70)


def agreement(table: pd.DataFrame) -> pd.Series:
    """At least three of the four rules that follow the market agree."""
    votes = trend(table) + momentum(table) + macd(table) + breakout(table)
    return _side(votes >= 3, votes <= -3)


RULES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "trend": trend,
    "momentum": momentum,
    "macd": macd,
    "breakout": breakout,
    "reversal": reversal,
    "agreement": agreement,
}
