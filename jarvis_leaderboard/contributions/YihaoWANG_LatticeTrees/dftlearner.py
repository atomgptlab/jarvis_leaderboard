"""Single-threaded ensembles on structure descriptors."""

import lightgbm as lgb
import numpy as np


def enrich(features, table):
    """Valence summaries, packing, and cell-metric descriptors."""
    z = np.zeros((120, len(next(iter(table.values())))))
    for row in table.values():
        z[int(row[10])] = row
    fraction = features[:, -120:].astype(float)
    val = z[:, 6:10].sum(axis=1)
    # Total valence-electron counts in the cell and reduced formula.
    mean = fraction @ val
    n = features[:, 1].astype(float)
    f = features[:, 0].astype(float)
    extra = [
        mean,
        np.rint(mean * f) % 2,
        np.rint(mean * n) % 2,
        np.rint(mean * f) % 8,
        np.rint(mean * n) % 8,
        np.rint(mean * f) % 18,
        mean / features[:, 9],
    ]
    for occupied in (z[:, 8], z[:, 9]):
        present = occupied > 0
        extra.extend(
            [
                fraction @ present,
                fraction @ occupied,
                np.rint(n * (fraction @ occupied)) % 2,
            ]
        )
    length = features[:, 17:20].astype(float)
    reciprocal = features[:, 20:23].astype(float)
    angles = features[:, 23:26]
    extra.extend(
        [
            length[:, 1] / length[:, 0],
            length[:, 2] / length[:, 1],
            length.max(1) - length.min(1),
            1.0 / reciprocal[:, 0],
            1.0 / reciprocal[:, 1],
            1.0 / reciprocal[:, 2],
            np.sum(np.abs(np.diff(length, axis=1)) < 0.001, axis=1),
            np.sum(angles < 1e-4, axis=1),
            np.sum(np.abs(angles - 0.5) < 1e-4, axis=1),
        ]
    )
    return np.column_stack([features, *extra]).astype(np.float32)


def predict(x, y, task, kind, leaves, seed, niter, trans, eta=0.068):
    c = x[:, 0] if task == "ph_heat_capacity" else np.ones(len(x))
    n = len(y)
    z = y / c[:n]
    if trans == "deficit":
        z = np.log(np.maximum(24.94338785 - z, 0.01))
    elif trans == "log":
        z = np.log(z)
    elif trans == "sqrt":
        z = np.sqrt(z)
    model = lgb.LGBMRegressor(
        objective=kind,
        alpha=0.5,
        n_estimators=niter,
        num_leaves=leaves,
        max_bin=127,
        min_child_samples=12,
        learning_rate=eta,
        reg_lambda=1.0,
        colsample_bytree=0.65,
        subsample=0.88,
        subsample_freq=1,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        min_split_gain=0.0,
        force_col_wise=True,
        deterministic=True,
    )
    model.fit(x[:n], z)
    yp = model.booster_.predict(x[n:], num_threads=1)
    if trans == "deficit":
        yp = 24.94338785 - np.exp(yp)
    elif trans == "log":
        yp = np.exp(yp)
    elif trans == "sqrt":
        yp = yp**2
    return yp * c[n:]
