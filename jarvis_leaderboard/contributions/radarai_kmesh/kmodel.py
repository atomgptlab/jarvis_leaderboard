"""Boosted trees and a small robust neural regressor for mesh length."""

import time
import numpy as np
from lightgbm import LGBMRegressor
from network import optimize

# Column groups are composition, ionic, contact, lattice and symmetry.
# Column order is fixed because training uses seeded feature subsampling.
CONFIGS = [
    ("xibc", 0.0, 43, 341, 1450, 0.066, 0.37, 10),
    ("xibcs", 0.0, 64, 253, 2300, 0.059, 0.31, 10),
    ("xbcis", 0.23, 95, 8292, 1250, 0.059, 0.29, 12),
]


def predict(blocks, y):
    start = time.monotonic()
    cut = len(y)

    def matrix(columns):
        return np.column_stack([blocks[k] for k in columns])

    predictions = []
    for cols, exponent, leaves, seed, rounds, lr, frac, minleaf in CONFIGS:
        x = matrix(cols)
        model = LGBMRegressor(
            objective="regression",
            n_jobs=1,
            force_col_wise=True,
            verbosity=-1,
            n_estimators=rounds,
            num_leaves=leaves,
            learning_rate=lr,
            subsample=0.84,
            subsample_freq=1,
            random_state=seed,
            colsample_bytree=frac,
            min_child_samples=minleaf,
            reg_lambda=0.35,
        )
        target = y**exponent if exponent else np.log(y)
        model.fit(x[:cut], target)
        raw = model.predict(x[cut:])
        pred = np.maximum(raw, 1.0e-8) ** (1.0 / exponent) if exponent else np.exp(raw)
        predictions.append(pred)
        print(
            "Tree seed", seed, "seconds", round(time.monotonic() - start, 3), flush=True
        )
        del model, x
    neural = optimize(
        matrix("xibcs"),
        y,
        cut,
        widths=(176, 92, 48),
        epochs=95,
        seed=486,
        lr=0.002,
        rate=0.13,
        delta=0.16,
    )
    blend = 0.9 * np.mean(predictions, axis=0) + 0.1 * neural
    # Correct a small tendency toward the center of the distribution,
    # then snap to the length increment present in the training labels.
    calibrated = blend + 0.02 * (blend - np.median(y))
    step = np.gcd.reduce(y.astype(int))
    assert step == 5 and np.all(y == np.rint(y))
    return np.maximum(step, step * np.rint(calibrated / step)).astype(int)
