"""Compares the models on the same unseen years.

python -m crypto_news.signals.experiment download data
python -m crypto_news.signals.experiment run data --model catboost --days 1
"""

import argparse
import logging
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from crypto_news.signals import models
from crypto_news.signals.data import CANDLES_PER_DAY, fetch_all, fetch_fear_and_greed
from crypto_news.signals.evaluation import (
    choose,
    direction_loss,
    hold_gains,
    judge,
    loss,
    predict_forward,
    run_trades,
    trade_gains,
)
from crypto_news.signals.features import (
    INDICATORS,
    MARKET,
    MOOD,
    UNIVERSE_SIZE,
    build_inputs,
    outcomes,
)

logger = logging.getLogger(__name__)

DAYS = [1, 3, 7]
MODELS: dict[str, tuple[models.Model, list[str]]] = {
    "usual": (models.usual, []),
    "logistic": (models.logistic, INDICATORS + MARKET + MOOD),
    "catboost": (models.catboost, INDICATORS + MARKET + MOOD),
    "catboost_without_mood": (models.catboost, INDICATORS + MARKET),
    "lstm": (models.lstm, INDICATORS + MARKET + MOOD),
}


def build_table(
    candles: Mapping[str, pd.DataFrame], mood: pd.Series, horizon: int, reward: float = 1
) -> pd.DataFrame:
    """One row for each coin and time, with the inputs and what happened afterwards."""
    results = pd.concat(
        {coin: outcomes(table, horizon, reward) for coin, table in candles.items()},
        names=["coin", "time"],
    )
    return build_inputs(candles, mood).merge(
        results.reset_index(), on=["coin", "time"], how="left", validate="one_to_one"
    )


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    candles = pd.concat(fetch_all(), names=["coin", "time"]).reset_index()
    candles.to_parquet(folder / "candles.parquet")
    fetch_fear_and_greed().rename("value").to_frame().to_parquet(folder / "mood.parquet")
    logger.info("%d candles of %d coins", len(candles), candles["coin"].nunique())


def load(folder: Path) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    table = pd.read_parquet(folder / "candles.parquet")
    candles = {
        str(coin): group.drop(columns="coin").set_index("time")
        for coin, group in table.groupby("coin", sort=False)
    }
    return candles, pd.read_parquet(folder / "mood.parquet")["value"]


def run(folder: Path, name: str, days: int) -> None:
    horizon = days * CANDLES_PER_DAY
    model, inputs = MODELS[name]
    predictions = predict_forward(build_table(*load(folder), horizon), inputs, horizon, model)
    target = folder / "predictions"
    target.mkdir(exist_ok=True)
    predictions.to_parquet(target / f"{name}-{days}.parquet")
    logger.info("%s, %d days: %d predictions", name, days, len(predictions))


def load_predictions(folder: Path, days: int) -> dict[str, pd.DataFrame]:
    """The predictions of every model, and of the average of the trees and the neural network."""
    found = {
        name: pd.read_parquet(folder / "predictions" / f"{name}-{days}.parquet") for name in MODELS
    }
    both = found["catboost"].copy()
    both[["up", "down"]] = (both[["up", "down"]] + found["lstm"][["up", "down"]]) / 2
    return {**found, "catboost_and_lstm": both}


def compare(folder: Path, days: int) -> pd.DataFrame:
    """The key figures of every model, and of simply holding the same coins."""
    found = load_predictions(folder, days)
    usual = found["usual"]
    first, last = usual["time"].min(), usual["time"].max()
    months = pd.period_range(first.tz_localize(None), last.tz_localize(None), freq="M")
    rows = {}
    for name, predictions in found.items():
        trades = run_trades(predictions, choose(predictions))
        rows[name] = {
            "chances_better": 100 * (1 - loss(predictions) / loss(usual)),
            "direction_better": 100 * (1 - direction_loss(predictions) / direction_loss(usual)),
            "trades": len(trades),
            "won": 100 * (trades["gain"] > 0).mean(),
            "per_trade": 100 * trades["gain"].mean(),
            **judge(trade_gains(trades, UNIVERSE_SIZE), months),
        }
    rows["hold"] = judge(hold_gains(load(folder)[0], usual), months)
    return pd.DataFrame(rows).T


def show(folder: Path) -> None:
    """Prints the comparison, on GitHub also as notes on the page of the run."""
    for days in DAYS:
        for name, row in compare(folder, days).round(3).iterrows():
            figures = ", ".join(f"{key} {value:g}" for key, value in row.dropna().items())
            print(f"::notice title={days} days, {name}::{figures}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "run", "show"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", choices=list(MODELS), nargs="+", default=list(MODELS))
    parser.add_argument("--days", type=int, choices=DAYS, default=1)
    arguments = parser.parse_args()
    if arguments.action == "download":
        download(arguments.folder)
    elif arguments.action == "run":
        for name in arguments.model:
            run(arguments.folder, name, arguments.days)
    else:
        show(arguments.folder)


if __name__ == "__main__":
    main()
