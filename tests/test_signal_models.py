"""The models must find a pattern that exists, and must not find one in pure chance."""

import numpy as np
import pandas as pd
import pytest

from crypto_news.signals import evaluation
from crypto_news.signals.evaluation import (
    COST,
    choose,
    direction_loss,
    predict_forward,
    run_trades,
)
from crypto_news.signals.experiment import MODELS, build_table

pytest.importorskip("catboost")
pytest.importorskip("sklearn")
pytest.importorskip("torch")

HORIZON = 6


def make_prices(seed: int, momentum: float) -> pd.DataFrame:
    """Random prices that tend to go on in the direction of the last day, if `momentum` is not 0."""
    random = np.random.default_rng(seed)
    count = 1400 * 6
    moves = random.normal(0, 0.012, count)
    for i in range(6, count):
        moves[i] += momentum * np.clip(moves[i - 6 : i].mean(), -0.01, 0.01)
    close = 100 * np.exp(np.cumsum(moves))
    opened = np.concatenate([[100], close[:-1]])
    wick = np.abs(random.normal(0, 0.004, (2, count)))
    return pd.DataFrame(
        {
            "open": opened,
            "high": np.maximum(opened, close) * (1 + wick[0]),
            "low": np.minimum(opened, close) * (1 - wick[1]),
            "close": close,
            "volume": random.uniform(1, 2, count) * 1e6,
        },
        index=pd.date_range("2019-01-01", periods=count, freq="4h", tz="UTC"),
    )


def make_table(momentum: float) -> pd.DataFrame:
    coins = ["BTC", "ETH", "SOL", "XRP", "BNB", "ADA", "TRX", "LTC", "LINK", "DOGE"]
    candles = {coin: make_prices(seed, momentum) for seed, coin in enumerate(coins)}
    days = pd.date_range("2018-12-01", periods=1500, freq="D", tz="UTC")
    mood = pd.Series(np.random.default_rng(99).uniform(0, 100, len(days)), index=days)
    return build_table(candles, mood, HORIZON)


@pytest.fixture(scope="module")
def chance() -> pd.DataFrame:
    return make_table(momentum=0)


@pytest.fixture(scope="module")
def pattern() -> pd.DataFrame:
    return make_table(momentum=0.8)


def judge_model(table: pd.DataFrame, name: str) -> tuple[float, pd.Series]:
    """How much more it knows about the direction, in percent, and what the trades earned."""
    model, inputs = MODELS[name]
    found = predict_forward(table, inputs, HORIZON, model)
    usual = predict_forward(table, [], HORIZON, MODELS["usual"][0])
    gains = run_trades(found, choose(found))["gain"] + COST
    better = 100 * (1 - direction_loss(found) / direction_loss(usual))
    print(
        f"{name}: direction {better:.2f}% better, {len(gains)} trades, before costs "
        f"{100 * gains.mean():.3f}% per trade, +/- {196 * gains.sem():.3f}"
    )
    return better, gains


@pytest.mark.parametrize("name", ["logistic", "catboost", "lstm"])
def test_models_find_a_real_pattern(
    pattern: pd.DataFrame, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "FIRST_TEST", pd.Timestamp("2022-01-01", tz="UTC"))
    better, gains = judge_model(pattern, name)
    assert better > 1
    assert gains.mean() > 3 * gains.sem()


@pytest.mark.parametrize("name", ["logistic", "catboost", "lstm"])
def test_models_find_nothing_in_pure_chance(
    chance: pd.DataFrame, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluation, "FIRST_TEST", pd.Timestamp("2022-01-01", tz="UTC"))
    better, gains = judge_model(chance, name)
    assert better < 0.2
    assert len(gains) < 30 or abs(gains.mean()) < 4 * gains.sem()
