"""Large time series models that others trained. They get the last candles and continue them.

Both return the change of the price that they expect. They are not trained again here, and are only
tested on the time after July 2024, which Kronos has not seen.
"""

import numpy as np
import pandas as pd

from crypto_news.signals.data import CANDLE

FIRST_UNSEEN = pd.Timestamp("2024-07-01", tz="UTC")
KRONOS_CONTEXT = 128
KRONOS_PATHS = 5
CHRONOS_CONTEXT = 512


def kronos(candles: pd.DataFrame, times: pd.DatetimeIndex, horizon: int) -> pd.Series:
    """Kronos was trained on the candles of 45 exchanges. Needs its code: shiyu-coder/Kronos."""
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer

    torch.manual_seed(7)
    predictor = KronosPredictor(
        Kronos.from_pretrained("NeoQuasar/Kronos-small"),
        KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base"),
        device="cpu",
        max_context=512,
    )
    # Kronos expects the time at which a candle opens, and the volume in coins and in dollars.
    table = candles.rename(columns={"volume": "amount"})
    table["volume"] = table["amount"] / table["close"]
    table.index = (table.index - CANDLE).tz_localize(None)
    expected = []
    for start in range(0, len(times), 16):
        frames, before, after = [], [], []
        for time in times[start : start + 16]:
            end = candles.index.get_loc(time) + 1
            frame = table.iloc[end - KRONOS_CONTEXT : end]
            frames.append(frame.reset_index(drop=True))
            before.append(pd.Series(frame.index))
            following = pd.date_range(frame.index[-1] + CANDLE, periods=horizon, freq=CANDLE)
            after.append(pd.Series(following))
        found = predictor.predict_batch(
            frames, before, after, horizon, top_p=0.9, sample_count=KRONOS_PATHS, verbose=False
        )
        expected += [
            path["close"].iloc[-1] / frame["close"].iloc[-1] - 1
            for path, frame in zip(found, frames, strict=True)
        ]
    return pd.Series(expected, index=times)


def chronos(candles: pd.DataFrame, times: pd.DatetimeIndex, horizon: int) -> pd.Series:
    """Chronos-2 by Amazon was trained on series of all kinds."""
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    price = np.log(candles["close"].to_numpy(dtype=np.float32))
    ends = candles.index.get_indexer(times) + 1
    inputs = [price[end - CHRONOS_CONTEXT : end] for end in ends]
    quantiles, _ = pipeline.predict_quantiles(
        inputs, prediction_length=horizon, quantile_levels=[0.5], batch_size=256
    )
    middle = [float(np.asarray(found).reshape(-1)[-1]) for found in quantiles]
    return pd.Series(np.exp(np.array(middle) - price[ends - 1]) - 1, index=times)


PRETRAINED = {"kronos": kronos, "chronos": chronos}
