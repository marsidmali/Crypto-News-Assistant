"""Tests a model the way it would have been used: always on time that it has never seen."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from crypto_news.signals.data import CANDLE
from crypto_news.signals.models import SEED, Model

FIRST_TEST = pd.Timestamp("2020-07-01", tz="UTC")
RETRAIN_MONTHS = 6
HALF_LIFE = pd.Timedelta(days=2 * 365)
# Buying and selling with fees and a slightly worse price, as a part of the traded amount.
COST = 0.0025
OUTCOMES = ["result", "long", "long_bars", "short", "short_bars"]


def predict_forward(
    table: pd.DataFrame, inputs: Sequence[str], horizon: int, model: Model
) -> pd.DataFrame:
    """Train every few months on the past, and predict the months after it.

    `table` has the inputs and the outcomes. The last `horizon` candles before a test are left out
    of the training, because their outcomes lie in the test. Newer rows count more than old ones.
    """
    known = table[table["result"].notna()]
    gap = CANDLE * (horizon + 1)
    parts = []
    for start in pd.date_range(FIRST_TEST, table["time"].max(), freq=f"{RETRAIN_MONTHS}MS"):
        rows = table[table["time"] < start + pd.DateOffset(months=RETRAIN_MONTHS)]
        age = start - known.loc[known["time"] < start - gap, "time"]
        weights = 0.5 ** (age / HALF_LIFE)
        chances = model(rows, weights, start, inputs)
        columns = ["time", "coin", "distance", *OUTCOMES]
        parts.append(rows.loc[rows["time"] >= start, columns].join(chances))
    return pd.concat(parts)


def choose(predictions: pd.DataFrame) -> pd.Series:
    """1 for long, -1 for short, 0 for no trade: only if the expected profit covers the costs."""
    edge = (predictions["up"] - predictions["down"]) * predictions["distance"]
    side = np.where(edge > COST, 1, np.where(edge < -COST, -1, 0))
    return pd.Series(side, index=predictions.index)


def run_trades(predictions: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
    """Trade every coin by itself, one position at a time, until target, stop or time is reached."""
    rows = predictions.assign(side=side)
    rows = rows[rows["result"].notna() & (rows["side"] != 0)].sort_values("time")
    trades = []
    for coin, group in rows.groupby("coin"):
        free = pd.Timestamp(0, tz="UTC")
        for row in group.itertuples():
            if row.time < free:
                continue
            long = row.side > 0
            free = row.time + CANDLE * (row.long_bars if long else row.short_bars)
            trades.append((free, coin, row.side, (row.long if long else row.short) - COST))
    table = pd.DataFrame(trades, columns=["time", "coin", "side", "gain"])
    return table.astype({"time": "datetime64[us, UTC]", "gain": float}).sort_values("time")


def trade_gains(trades: pd.DataFrame, coins: int) -> pd.Series:
    """What the trades added to the money over time, if each coin gets an equal, constant part."""
    return trades.groupby("time")["gain"].sum() / coins


def hold_gains(candles: Mapping[str, pd.DataFrame], predictions: pd.DataFrame) -> pd.Series:
    """What owning an equal, constant part of each of the same coins would have added."""
    change = pd.DataFrame({coin: table["close"].pct_change() for coin, table in candles.items()})
    owned = predictions.pivot(index="time", columns="coin", values="distance").notna()
    following = change.shift(-1).reindex(index=owned.index, columns=owned.columns)
    return following.where(owned).mean(axis=1).fillna(0)


def judge(gains: pd.Series, months: pd.PeriodIndex) -> dict[str, float]:
    """The key figures in percent. The true average month lies in the range with 95% confidence."""
    curve = 100 * gains.sort_index().cumsum()
    by_month = gains.groupby(gains.index.tz_localize(None).to_period("M")).sum()
    monthly = 100 * by_month.reindex(months, fill_value=0).to_numpy(dtype=float)
    draws = np.random.default_rng(SEED).choice(monthly, (10_000, len(monthly))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "total": float(curve.iloc[-1]) if len(curve) else 0.0,
        "worst_drop": float((curve - curve.cummax().clip(lower=0)).min()) if len(curve) else 0.0,
        "month": float(monthly.mean()),
        "month_low": float(low),
        "month_high": float(high),
    }


def loss(predictions: pd.DataFrame) -> float:
    """How wrong the chances are. Lower is better."""
    known = predictions[predictions["result"].notna()]
    chance = np.select(
        [known["result"] == 1, known["result"] == -1],
        [known["up"], known["down"]],
        1 - known["up"] - known["down"],
    )
    return float(-np.log(np.clip(chance, 1e-6, 1)).mean())


def direction_loss(predictions: pd.DataFrame) -> float:
    """How wrong the chances are for up against down, if one of the two prices was reached.

    How much a price moves is much easier to predict than the direction. A model that only knows
    the first has a low `loss`, but cannot earn anything with it.
    """
    moved = predictions[predictions["result"].isin([1, -1])]
    up = moved["up"] / (moved["up"] + moved["down"])
    chance = np.where(moved["result"] == 1, up, 1 - up)
    return float(-np.log(np.clip(chance, 1e-6, 1)).mean())
