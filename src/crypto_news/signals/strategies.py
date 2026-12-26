"""Tests rules and pre-trained models on the most traded coins.

    python -m crypto_news.signals.strategies forecast data --model kronos --days 1 --part 0
    python -m crypto_news.signals.strategies show data

What looks best until June 2024 is chosen, and only the time after that shows if it really works.
"""

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_news.signals.data import CANDLES_PER_DAY
from crypto_news.signals.evaluation import (
    COST,
    FIRST_TEST,
    choose,
    hold_gains,
    judge,
    run_trades,
    trade_gains,
)
from crypto_news.signals.experiment import DAYS, build_table, load
from crypto_news.signals.pretrained import FIRST_UNSEEN, PRETRAINED
from crypto_news.signals.rules import RULES

COINS = 10
REWARDS = [1, 2]
PARTS = 4
LEARNED = ["logistic", "catboost", "lstm"]


def largest(
    candles: Mapping[str, pd.DataFrame], mood: pd.Series, days: int, reward: float
) -> pd.DataFrame:
    table = build_table(candles, mood, days * CANDLES_PER_DAY, reward)
    return table[(table["place"] <= COINS) & (table["time"] >= FIRST_TEST)]


def follow_gains(
    candles: Mapping[str, pd.DataFrame], table: pd.DataFrame, side: pd.Series
) -> pd.Series:
    """The gains of a position that is kept for as long as the rule says so."""
    position = table.assign(side=side).pivot(index="time", columns="coin", values="side").fillna(0)
    change = pd.DataFrame({coin: rows["close"].pct_change() for coin, rows in candles.items()})
    following = change.shift(-1).reindex(index=position.index, columns=position.columns).fillna(0)
    costs = (position - position.shift(fill_value=0)).abs() * COST / 2
    return (position * following - costs).sum(axis=1) / COINS


def forecast(folder: Path, name: str, days: int, part: int) -> None:
    """Saves the changes that a pre-trained model expects, once per period and coin."""
    candles, mood = load(folder)
    table = largest(candles, mood, days, 1)
    day = (table["time"] - FIRST_UNSEEN).dt.days
    asked = table[
        (table["time"] >= FIRST_UNSEEN) & (table["time"].dt.hour == 0) & (day % days == 0)
    ]
    coins = sorted(asked["coin"].unique())[part::PARTS]
    found = {}
    for coin in coins:
        times = pd.DatetimeIndex(asked.loc[asked["coin"] == coin, "time"])
        found[coin] = PRETRAINED[name](candles[coin], times, days * CANDLES_PER_DAY)
        print(coin, len(times), "forecasts", flush=True)
    target = folder / "forecasts"
    target.mkdir(exist_ok=True)
    result = pd.concat(found, names=["coin", "time"]).rename("expected").reset_index()
    result.to_parquet(target / f"{name}-{days}-{part}.parquet")


def load_sides(folder: Path, table: pd.DataFrame, days: int) -> dict[str, pd.Series]:
    """What every rule and every model would have done for each row of the table."""
    sides = {name: rule(table) for name, rule in RULES.items()}
    keys = table[["coin", "time", "distance"]]
    for name in LEARNED:
        file = folder / "predictions" / f"{name}-{days}.parquet"
        found = pd.read_parquet(file, columns=["coin", "time", "up", "down"])
        rows = keys.merge(found, on=["coin", "time"], how="left").set_index(table.index)
        sides[name] = choose(rows)
    for name in PRETRAINED:
        files = sorted((folder / "forecasts").glob(f"{name}-{days}-*.parquet"))
        if files:
            found = pd.concat([pd.read_parquet(file) for file in files])
            rows = keys.merge(found, on=["coin", "time"], how="left").set_index(table.index)
            expected = rows["expected"]
            sides[name] = pd.Series(
                np.where(expected > COST, 1, np.where(expected < -COST, -1, 0)), index=table.index
            )
    return sides


def compare(folder: Path) -> pd.DataFrame:
    candles, mood = load(folder)
    rows = []

    def add(name: str, exit_: str, gains: pd.Series, trades: pd.DataFrame | None = None) -> None:
        row: dict[str, object] = {"name": name, "exit": exit_}
        for period, start, end in (
            ("before", FIRST_TEST, FIRST_UNSEEN),
            ("after", FIRST_UNSEEN, pd.Timestamp.now("UTC")),
        ):
            inside = gains[(gains.index >= start) & (gains.index < end)]
            last = end - pd.Timedelta(days=1)
            months = pd.period_range(start.tz_localize(None), last.tz_localize(None), freq="M")
            row |= {f"{key} {period}": value for key, value in judge(inside, months).items()}
            if trades is not None:
                some = trades[(trades["time"] >= start) & (trades["time"] < end)]
                row[f"trades {period}"] = len(some)
                row[f"won {period}"] = 100 * (some["gain"] > 0).mean()
        rows.append(row)

    for days in DAYS:
        for reward in REWARDS:
            table = largest(candles, mood, days, reward)
            for name, side in load_sides(folder, table, days).items():
                trades = run_trades(table, side)
                add(name, f"{days} days, {reward}:1", trade_gains(trades, COINS), trades)
    for name, rule in RULES.items():
        add(name, "rule changes", follow_gains(candles, table, rule(table)))
    add("hold", "never", hold_gains(candles, table))
    return pd.DataFrame(rows)


def show(folder: Path) -> None:
    table = compare(folder).sort_values("month before", ascending=False)
    for period in ("before", "after"):
        print(f"\n{period} July 2024 (percent; sorted by the result before)")
        columns = ["trades", "won", "total", "worst_drop", "month", "month_low", "month_high"]
        part = table[["name", "exit", *(f"{column} {period}" for column in columns)]]
        print(part.set_axis(["name", "exit", *columns], axis=1).round(2).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["forecast", "show"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", choices=list(PRETRAINED), default="chronos")
    parser.add_argument("--days", type=int, choices=DAYS, default=1)
    parser.add_argument("--part", type=int, choices=range(PARTS), default=0)
    arguments = parser.parse_args()
    if arguments.action == "forecast":
        forecast(arguments.folder, arguments.model, arguments.days, arguments.part)
    else:
        show(arguments.folder)


if __name__ == "__main__":
    main()
