"""Structure-only gradient boosting for binary property screening."""

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from valence import enrich


def descriptors(base, table):
    out = enrich(base, table)
    values = np.zeros((120, len(next(iter(table.values())))))
    for row in table.values():
        values[int(row[10])] = row
    f = base[:, -120:].astype(float)
    num = np.arange(120)
    group = values[:, 1]
    val = values[:, 6:10].sum(1)
    alkali = (group < 3) & (group > 0)
    transition = (group >= 3) & (group <= 12)
    noble = group == 18
    pblock = (group >= 13) & (group <= 17)
    electron = f @ val
    count = np.rint(f * base[:, 0:1])
    half, full = np.rint(base[:, 0] * electron), np.rint(base[:, 1] * electron)
    zintl = np.where(alkali, group, np.where(pblock, group - 18, 0.0))
    octet = f @ zintl
    zcharge = f @ np.where(transition, np.minimum(4.0, group), zintl)
    extra = [
        octet,
        zcharge,
        half,
        full,
        np.abs(octet),
        np.abs(zcharge),
        np.mod(half, 4),
        np.mod(full, 4),
        np.rint(f @ num * base[:, 0]) % 2,
        f @ ((values[:, 8] > 0) & (values[:, 8] < 10)),
        f @ ((values[:, 9] > 0) & (values[:, 9] < 14)),
        f @ (values[:, 8] == 5),
        f @ (values[:, 9] == 7),
    ]
    for mask in [
        alkali,
        transition,
        pblock,
        noble,
        group == 16,
        group == 17,
        group == 15,
        (group == 14),
        (group == 13),
        (group == 11),
        (group == 12),
        (num >= 21) & (num <= 29),
        (num >= 39) & (num <= 47),
        (num >= 57) & (num <= 71),
        (num >= 72) & (num <= 79),
        np.isin(num, [6, 7, 8, 9, 15, 16, 17, 34, 35, 53]),
    ]:
        extra += [f @ mask, count @ mask]
    for col in (1, 2, 3, 5, 6, 7, 8, 9, 11, 12):
        v = values[:, col]
        mean = f @ v
        dev = np.sqrt(np.maximum(0, f @ (v * v) - mean * mean))
        extra.extend([dev, mean / (dev + 0.4)])
    return np.column_stack([out, *extra]).astype(np.float32)


def take_split(features, ids, digests, split, final):
    index = {k: i for i, k in enumerate(ids)}
    idx = lambda key: index[key]

    def fingerprint(k):
        row = features[idx(k)]
        return np.round(row, 4).tobytes()

    def disjoint(keys, protected):
        direct = {digests[idx(k)] for k in protected}
        known = {fingerprint(k) for k in protected}
        return [
            k
            for k in keys
            if digests[idx(k)] not in direct and fingerprint(k) not in known
        ]

    reserved = list(split["test"])
    if final:
        check = reserved
        fitting = {**split["train"], **split["val"]}
        train = disjoint(fitting, reserved)
        labels = None
    else:
        check = disjoint(split["val"], reserved)
        fitting = split["train"]
        train = disjoint(fitting, reserved + list(split["val"]))
        labels = np.array([int(split["val"][k]) for k in check])
    assert not set(check) & set(train)
    target = np.array([int(fitting[k]) for k in train])
    rows = features[[idx(k) for k in train + check]]
    return rows, target, labels, check, len(fitting) - len(train)


def vote(x, y, leaf, seed, iters, eta=0.07):
    model = lgb.LGBMClassifier(
        n_estimators=iters,
        objective="binary",
        num_leaves=leaf,
        min_child_samples=12,
        learning_rate=eta,
        colsample_bytree=0.60,
        reg_lambda=1.0,
        subsample=0.88,
        subsample_freq=1,
        max_bin=127,
        random_state=seed,
        n_jobs=1,
        force_col_wise=True,
        deterministic=True,
        verbose=-1,
    )
    model.fit(x[: len(y)], y)
    return model.booster_.predict(x[len(y) :], num_threads=1)


def forest(x, y):
    model = ExtraTreesClassifier(
        n_estimators=240,
        max_features="sqrt",
        min_samples_leaf=1,
        bootstrap=False,
        n_jobs=1,
        random_state=19,
    )
    model.fit(x[: len(y)], y)
    return model.predict_proba(x[len(y) :])[:, 1]


PARAMS = [(31, 273, 350), (63, 385, 290), (15, 903, 590)]


def forecast(features, ids, digests, split, table, config):
    rows, y, _, holdout, removed = take_split(features, ids, digests, split, True)
    x = descriptors(rows, table)
    weights = np.asarray(config["weights"], float)
    if weights.shape != (4,) or np.any(weights < 0) or abs(weights.sum() - 1) > 1.0e-8:
        raise ValueError("Invalid ensemble")
    prob = np.zeros(len(holdout))
    for j, w in enumerate(weights):
        if w > 0:
            prob += w * (vote(x, y, *PARAMS[j]) if j < 3 else forest(x, y))
    if not np.isfinite(prob).all():
        raise ValueError("Invalid probability")
    result = dict(zip(holdout, (prob >= config["threshold"]).astype(int)))
    print(
        f"  {len(y)} fit, {removed} excluded, {len(holdout)} test, min threshold margin {np.min(np.abs(prob - config['threshold'])):.8g}",
        flush=True,
    )
    return result
