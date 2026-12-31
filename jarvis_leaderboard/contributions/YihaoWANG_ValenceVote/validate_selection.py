"""Optional reproduction of model and threshold selection on validation data."""

import json

import numpy as np
from run import ELEMENTS, HERE, feature_table, get_split, load, periodic_table
from voter import PARAMS, descriptors, forest, take_split, vote


def select(rows, y, labels, table):
    x = descriptors(rows, table)
    scores = [vote(x, y, *params) for params in PARAMS]
    weights = [[1 / 3] * 3 + [0], [0, 1, 0, 0]]
    # Keep the extra forest for smaller datasets only.
    if len(y) < 25000:
        scores.append(forest(x, y))
        weights.append([0.2, 0.2, 0.2, 0.4])
    probabilities = np.vstack(scores)
    best = -1
    for candidate in weights:
        raw = np.asarray(candidate[: len(scores)]) @ probabilities
        for cut in [0.50, 0.46, 0.54, 0.42, 0.58]:
            acc = [
                np.mean((raw >= cut + delta) == labels) for delta in [-0.02, 0.0, 0.02]
            ]
            criterion = (acc[0] + 2 * acc[1] + acc[2]) / 4.0 - 0.006 * abs(0.5 - cut)
            if criterion > best + 1.0e-10:
                best = criterion
                chosen = {"weights": candidate, "threshold": cut}
                validation = float(acc[1])
    return chosen, validation


def main():
    configs = json.loads((HERE / "parameters.json").read_text(encoding="utf8"))
    splits = {task: get_split(task) for task in configs}
    for split in splits.values():
        split["test"] = dict.fromkeys(split["test"])
    wanted = {k for split in splits.values() for part in split.values() for k in part}
    table = periodic_table(json.loads(load("magpie.json", ELEMENTS)))
    matrix, signatures = feature_table(wanted, table)
    ids = list(matrix)
    base = np.asarray([matrix[k] for k in ids])
    digests = [signatures[k] for k in ids]
    for task, cfg in configs.items():
        rows, y, labels, _, _ = take_split(base, ids, digests, splits[task], False)
        chosen, validation = select(rows, y, labels, table)
        print(task, chosen, len(y), len(labels), f"{validation:.6f}", flush=True)
        if chosen != cfg:
            raise ValueError(f"Model selection mismatch for {task}")


if __name__ == "__main__":
    main()
