"""The models that are compared. Each one learns from the past and returns chances for the future.

A model gets all rows up to the end of the time to predict, a weight for each row that it may learn
from, the start of the time to predict, and the names of the inputs. It returns the chance that the
upper price is reached first ("up"), and the chance for the lower one ("down").
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Model = Callable[[pd.DataFrame, pd.Series, pd.Timestamp, Sequence[str]], pd.DataFrame]

SEED = 7
CLASSES = [-1, 0, 1]


def _split(
    rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return rows.loc[weights.index], rows[rows["time"] >= start]


def _chances(values: NDArray[np.float64], index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame({"up": values[:, 2], "down": values[:, 0]}, index=index)


def usual(
    rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp, inputs: Sequence[str]
) -> pd.DataFrame:
    """Always names how often each outcome happened so far. Useful models must be better."""
    past, future = _split(rows, weights, start)
    shares = [weights[past["result"] == label].sum() / weights.sum() for label in CLASSES]
    return _chances(np.tile(shares, (len(future), 1)), future.index)


def logistic(
    rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp, inputs: Sequence[str]
) -> pd.DataFrame:
    """The simplest model that learns: every input pushes the chance up or down a bit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    past, future = _split(rows, weights, start)
    columns = list(inputs)
    middle = past[columns].median()
    model = make_pipeline(
        QuantileTransformer(output_distribution="normal", random_state=SEED),
        LogisticRegression(C=0.01, max_iter=500),
    )
    model.fit(
        past[columns].fillna(middle),
        past["result"].astype(int),
        logisticregression__sample_weight=weights,
    )
    return _chances(model.predict_proba(future[columns].fillna(middle)), future.index)


def catboost(
    rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp, inputs: Sequence[str]
) -> pd.DataFrame:
    """Many small decision trees, each correcting the ones before it."""
    from catboost import CatBoostClassifier, Pool

    past, future = _split(rows, weights, start)
    columns = ["coin", *inputs]
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=300,
        depth=5,
        learning_rate=0.04,
        l2_leaf_reg=20,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        Pool(past[columns], past["result"].astype(int), cat_features=["coin"], weight=weights)
    )
    return _chances(model.predict_proba(future[columns]), future.index)


def lstm(
    rows: pd.DataFrame, weights: pd.Series, start: pd.Timestamp, inputs: Sequence[str]
) -> pd.DataFrame:
    """A neural network that reads the last week of each coin candle by candle."""
    import torch
    from torch import nn

    length, every, epochs, batch, size = 42, 3, 5, 512, 32
    torch.manual_seed(SEED)
    rows = rows.sort_values(["coin", "time"])
    columns = list(inputs)
    past = rows.loc[weights.index, columns]
    middle, spread = past.median(), past.std().replace(0, 1)
    values = ((rows[columns] - middle) / spread).clip(-5, 5).fillna(0).to_numpy(np.float32)
    features = torch.from_numpy(values)

    # A row can only be used if the candles of the week before it are there without a gap.
    begin = rows.groupby("coin")["time"].shift(length - 1)
    complete = (rows["time"] - begin == pd.Timedelta(hours=4 * (length - 1))).to_numpy()
    row_weights = weights.reindex(rows.index)
    known, asked = row_weights.notna().to_numpy(), (rows["time"] >= start).to_numpy()
    labels = torch.from_numpy(rows["result"].fillna(0).to_numpy(np.int64) + 1)
    importance = torch.from_numpy(row_weights.fillna(0).to_numpy(np.float32))
    steps = torch.arange(1 - length, 1)

    memory = nn.LSTM(len(columns), size, batch_first=True)
    output = nn.Sequential(nn.Dropout(0.3), nn.Linear(size, len(CLASSES)))
    parameters = [*memory.parameters(), *output.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=2e-3, weight_decay=0.05)
    # Neighbouring rows are almost the same, so every third one is enough.
    training = torch.from_numpy(np.flatnonzero(known & complete)[::every])
    for _ in range(epochs):
        for picked in training[torch.randperm(len(training))].split(batch):
            states, _ = memory(features[picked[:, None] + steps])
            loss = nn.functional.cross_entropy(
                output(states[:, -1]), labels[picked], reduction="none"
            )
            optimizer.zero_grad()
            ((loss * importance[picked]).sum() / importance[picked].sum()).backward()
            nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()

    output.eval()
    chances = usual(rows, weights, start, inputs)
    wanted = torch.from_numpy(np.flatnonzero(asked & complete))
    with torch.no_grad():
        parts = [
            output(memory(features[picked[:, None] + steps])[0][:, -1]).softmax(1)
            for picked in wanted.split(4096)
        ]
    predicted = _chances(torch.cat(parts).double().numpy(), rows.index[wanted.numpy()])
    chances.loc[predicted.index] = predicted
    return chances
