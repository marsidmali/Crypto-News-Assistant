import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_news.signals.data import fetch_candles, split_restarts
from crypto_news.signals.evaluation import (
    COST,
    choose,
    direction_loss,
    hold_gains,
    judge,
    loss,
    predict_forward,
    run_trades,
    trade_gains,
)
from crypto_news.signals.experiment import build_table
from crypto_news.signals.features import INDICATORS, build_inputs, indicators, outcomes
from crypto_news.signals.models import usual
from crypto_news.signals.rules import RULES
from crypto_news.signals.strategies import follow_gains


def make_candles(count: int, seed: int = 1, start: str = "2019-01-01") -> pd.DataFrame:
    random = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(random.normal(0, 0.01, count)))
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
        index=pd.date_range(start, periods=count, freq="4h", tz="UTC"),
    )


@pytest.fixture(scope="module")
def candles() -> dict[str, pd.DataFrame]:
    return {coin: make_candles(5000, seed) for seed, coin in enumerate(["BTC", "ETH", "SOL"])}


@pytest.fixture(scope="module")
def mood() -> pd.Series:
    days = pd.date_range("2018-12-01", periods=900, freq="D", tz="UTC")
    return pd.Series(np.arange(900) % 100, index=days, dtype=float)


def test_inputs_do_not_change_when_the_future_does(
    candles: dict[str, pd.DataFrame], mood: pd.Series
) -> None:
    moment = candles["BTC"].index[3000]
    changed = {coin: table.copy() for coin, table in candles.items()}
    for table in changed.values():
        table.loc[table.index > moment] *= 3
    other_mood = mood.copy()
    other_mood[other_mood.index > moment - pd.Timedelta(days=1)] = 0

    before = build_inputs(candles, mood)
    after = build_inputs(changed, other_mood)

    def known(table: pd.DataFrame) -> pd.DataFrame:
        return table[table["time"] <= moment].reset_index(drop=True)

    assert len(known(before)) > 1000
    pd.testing.assert_frame_equal(known(before), known(after))


def test_indicators_have_no_infinite_values(candles: dict[str, pd.DataFrame]) -> None:
    table = indicators(candles["BTC"])
    assert list(table) == INDICATORS
    assert np.isfinite(table.iloc[1200:].to_numpy()).all()


def shaped(moves: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Calm candles, followed by (high, low, close) relative to the price at which they start."""
    table = make_candles(200)
    price = table["close"].iloc[-1]
    index = pd.date_range(table.index[-1], periods=len(moves) + 1, freq="4h")[1:]
    rows = [[price, price * h, price * low, price * c, 1e6] for h, low, c in moves]
    return pd.concat([table, pd.DataFrame(rows, index=index, columns=table.columns)])


@pytest.mark.parametrize(
    ("moves", "result", "bars"),
    [
        ([(1.0, 1.0, 1.0), (1.5, 1.0, 1.0), (1.0, 0.5, 1.0)], 1, 2),
        ([(1.0, 0.5, 1.0), (1.5, 1.0, 1.0), (1.0, 1.0, 1.0)], -1, 1),
        ([(1.0, 1.0, 1.0), (1.001, 0.999, 1.0), (1.0, 1.0, 1.001)], 0, 3),
    ],
)
def test_outcome_is_what_the_price_reached_first(
    moves: list[tuple[float, float, float]], result: int, bars: int
) -> None:
    table = shaped(moves)
    row = outcomes(table, 3).iloc[-4]
    assert (row["result"], row["long_bars"], row["short_bars"]) == (result, bars, bars)
    gain = row["distance"] * result if result else 0.001
    assert row["long"] == pytest.approx(gain)
    assert row["short"] == pytest.approx(-gain)


def test_long_and_short_lose_when_one_candle_reaches_both_prices() -> None:
    row = outcomes(shaped([(1.5, 0.5, 1.0)] * 3), 3).iloc[-4]
    assert row["long"] == row["short"] == -row["distance"]


def test_a_target_twice_as_far_as_the_stop_is_reached_later() -> None:
    table = make_candles(200)
    distance = outcomes(table, 3)["distance"].iloc[-1]
    row = outcomes(
        shaped([(1 + 1.2 * distance, 1, 1), (1 + 2.2 * distance, 1, 1), (1, 1, 1)]), 3, 2
    )
    assert row["result"].iloc[-4] == 1
    assert row["long"].iloc[-4] == pytest.approx(2 * distance)
    assert (row["long_bars"].iloc[-4], row["short_bars"].iloc[-4]) == (2, 1)
    assert row["short"].iloc[-4] == pytest.approx(-distance)


def test_a_kept_position_pays_when_it_changes() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    candles = {"BTC": pd.DataFrame({"close": [100.0, 110.0, 99.0, 99.0]}, index=times)}
    table = pd.DataFrame({"time": times, "coin": "BTC"})
    gains = 10 * follow_gains(candles, table, pd.Series([1, -1, -1, 0]))
    assert list(gains) == pytest.approx([0.1 - COST / 2, 0.1 - COST, 0, -COST / 2])


def test_rules_follow_a_rising_and_a_falling_price() -> None:
    steps = np.where(np.arange(600) < 400, 0.004, -0.004)
    table = make_candles(600)
    table["close"] = 100 * np.exp(np.cumsum(steps))
    table["high"], table["low"] = table["close"] * 1.001, table["close"] * 0.999
    rows = indicators(table)
    for name in ("trend", "momentum", "breakout", "agreement"):
        side = RULES[name](rows)
        assert (side.iloc[350], side.iloc[599]) == (1, -1), name
    assert (RULES["reversal"](rows).iloc[350], RULES["reversal"](rows).iloc[599]) == (-1, 1)


def test_outcomes_are_unknown_until_the_time_is_over(candles: dict[str, pd.DataFrame]) -> None:
    results = outcomes(candles["BTC"], 6)["result"]
    assert results.iloc[-6:].isna().all()
    assert results.iloc[300:-6].notna().all()


def test_a_model_never_learns_from_outcomes_of_the_time_it_predicts(
    candles: dict[str, pd.DataFrame], mood: pd.Series
) -> None:
    horizon = 18
    starts = []

    def spy(
        rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp, inputs: list[str]
    ) -> pd.DataFrame:
        past = rows.loc[weights.index]
        assert past["result"].notna().all()
        assert past["time"].max() + pd.Timedelta(hours=4 * horizon) < start
        assert weights.loc[past["time"].idxmax()] > weights.loc[past["time"].idxmin()]
        starts.append(start)
        return usual(rows, weights, start, inputs)

    table = build_table(candles, mood, horizon)
    predictions = predict_forward(table, [], horizon, spy)

    assert len(starts) == 2
    assert not predictions.duplicated(["time", "coin"]).any()
    assert predictions["time"].min() == starts[0]
    assert predictions["time"].max() == table["time"].max()


def test_trades_only_when_the_expected_profit_covers_the_costs() -> None:
    predictions = pd.DataFrame(
        {"up": [0.6, 0.41, 0.2], "down": [0.2, 0.4, 0.6], "distance": [0.05, 0.05, 0.05]}
    )
    assert list(choose(predictions)) == [1, 0, -1]


def test_a_coin_has_one_open_trade_at_a_time() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    predictions = pd.DataFrame(
        {
            "time": times,
            "coin": "BTC",
            "result": [1, 1, -1, np.nan],
            "long_bars": [2, 1, 1, np.nan],
            "short_bars": [1, 1, 1, np.nan],
            "long": [0.05, 0.05, -0.05, np.nan],
            "short": [-0.05, -0.05, 0.05, np.nan],
        }
    )
    trades = run_trades(predictions, pd.Series([1, 1, -1, 1]))
    assert list(trades["time"]) == [times[2], times[3]]
    assert list(trades["gain"]) == pytest.approx([0.05 - COST, 0.05 - COST])


def test_key_figures_of_a_small_example() -> None:
    times = pd.to_datetime(["2024-01-10", "2024-01-20", "2024-03-05"], utc=True)
    trades = pd.DataFrame({"time": times, "gain": [0.10, -0.04, 0.06]})
    months = pd.period_range("2024-01", "2024-03", freq="M")
    figures = judge(trade_gains(trades, 2), months)
    assert figures["total"] == pytest.approx(6)
    assert figures["worst_drop"] == pytest.approx(-2)
    assert figures["month"] == pytest.approx(2)
    assert -0.01 < figures["month_low"] < 2 < figures["month_high"] < 3.01


def test_holding_earns_the_next_change_of_the_coins_owned_at_the_time() -> None:
    times = pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC")
    candles = {
        "BTC": pd.DataFrame({"close": [100.0, 110.0, 110.0]}, index=times),
        "ETH": pd.DataFrame({"close": [100.0, 130.0, 65.0]}, index=times),
    }
    owned = pd.DataFrame(
        {"time": [times[0], times[0], times[1]], "coin": ["BTC", "ETH", "ETH"], "distance": 0.1}
    )
    assert list(hold_gains(candles, owned)) == pytest.approx([0.2, -0.5])


def test_a_model_that_never_trades_earns_nothing() -> None:
    times = pd.date_range("2024-01-01", periods=2, freq="4h", tz="UTC")
    predictions = pd.DataFrame(
        {"time": times, "coin": "BTC", "result": 1, "long": 0.1, "short": -0.1}
    )
    trades = run_trades(predictions, pd.Series([0, 0]))
    figures = judge(trade_gains(trades, 20), pd.period_range("2024-01", "2024-02", freq="M"))
    assert set(figures.values()) == {0}


def test_loss_is_lower_for_better_chances() -> None:
    table = pd.DataFrame({"result": [1, -1, 0], "up": [0.8, 0.1, 0.1], "down": [0.1, 0.8, 0.1]})
    assert loss(table) == pytest.approx(-np.log(0.8))
    assert loss(table) < loss(table.assign(up=1 / 3, down=1 / 3))


def test_knowing_only_how_much_a_price_moves_is_not_knowing_the_direction() -> None:
    table = pd.DataFrame({"result": [1, -1, 0], "up": [0.45, 0.45, 0.1], "down": [0.45, 0.45, 0.1]})
    unsure = table.assign(up=1 / 3, down=1 / 3)
    assert loss(table) < loss(unsure)
    assert direction_loss(table) == pytest.approx(direction_loss(unsure))


def test_a_coin_that_stopped_and_came_back_counts_as_a_new_one() -> None:
    old, new = make_candles(100), make_candles(100, start="2019-02-15")
    parts = split_restarts("LUNA", pd.concat([old, new]))
    assert {name: len(table) for name, table in parts.items()} == {"LUNA": 100, "LUNA-2": 100}


def test_history_is_read_page_by_page_without_the_open_candle() -> None:
    now = pd.Timestamp.now("UTC").floor("4h")
    opened = [int(t.timestamp() * 1000) for t in pd.date_range(end=now, periods=1500, freq="4h")]

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.params["symbol"] != "BTCUSDT":
            return httpx.Response(400, json={"code": -1121})
        start = int(request.url.params["startTime"])
        page = [t for t in opened if t >= start][:1000]
        return httpx.Response(200, json=[[t, "1", "3", "0.5", "2", "9", 0, "7"] for t in page])

    client = httpx.Client(transport=httpx.MockTransport(answer))
    table = fetch_candles(client, "BTC")
    assert len(table) == 1499
    assert table.index[-1] == now
    assert list(table.iloc[0]) == [1, 3, 0.5, 2, 7]
    assert fetch_candles(client, "NOPE").empty
