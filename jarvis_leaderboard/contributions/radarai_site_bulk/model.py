"""Site encoder, crystal pooling and robust ensembles for bulk modulus."""

import numpy as np
from scipy.special import expit


def batch_indices(n, selection, batch):
    start = np.r_[0, np.cumsum(n)]
    for k in range(0, len(selection), batch):
        rows = selection[k : k + batch]
        count = n[rows]
        offsets = np.cumsum(count) - count
        belongs = np.repeat(np.arange(len(rows)), count)
        atoms = (start[rows] - offsets)[belongs] + np.arange(count.sum())
        yield rows, atoms, offsets, belongs, 1 / count[:, None].astype("f4")


def prepare(data, train, scale, smooth):
    x, site, z = [data[k] for k in ("f", "site", "z")]
    mask = np.isin(site, train)
    t = x[mask].astype(float)
    x = (x - t.mean(axis=0)) / np.maximum(t.std(axis=0), 1e-6)
    x = np.arcsinh(x) if smooth else np.clip(x, -4.0, 4.0)
    indicator = np.eye(118, dtype="f4")[z] * scale
    x = np.column_stack((x, indicator))
    x = x[:, np.ptp(x[mask], axis=0) > 1.0e-6].astype("f4", order="C")
    return x


def initialize(widths, rng):
    pars = []
    for i, j in zip(widths, widths[1:]):
        w = rng.normal(size=(i, j)).astype("f4") * np.sqrt((1.8 if j > 1 else 0.03) / i)
        pars.extend([w, np.zeros(j, dtype="f4")])
    return pars


def forward(x, theta, ofs, ix, w):
    layers = []
    for i in range(0, len(theta) - 2, 2):
        if i == 4:
            mean = np.add.reduceat(x, ofs, axis=0) * w
            center = x - mean[ix]
            std = np.sqrt(np.add.reduceat(center**2, ofs, axis=0) * w + 0.002)
            x = np.column_stack([mean, std])
        bias = theta[i + 1]
        z = x @ theta[i] + bias
        h = expit(z)
        layers.append((x, h * (1 + z * (1 - h))))
        x = z * h
    layers.append((x, None))
    return (x @ theta[-2] + theta[-1]).ravel(), (center, std, layers)


def backward(delta, cache, theta, ix, w):
    center, std, layers = cache
    grads = [None] * len(theta)
    d = delta[:, None]
    for i in reversed(range(len(layers))):
        x, act = layers[i]
        if act is not None:
            d *= act
        grads[i * 2] = x.T @ d
        grads[i * 2 + 1] = d.sum(axis=0)
        if i:
            d = d @ theta[i * 2].T
        if i == 2:
            a, b = np.split(d, 2, axis=1)
            d = (a * w)[ix] + center * (b * w / std)[ix]
    return grads


def fit_one(
    data,
    y,
    tr,
    va,
    seed=217,
    width=(96, 56, 48, 24),
    batch=160,
    epochs=110,
    lr=0.0026,
    power=1.25,
    scale=3.4,
    smooth=True,
    objective="weighted",
    prior=95.0,
):
    x = prepare(data, tr, scale, smooth)
    n, vol = data["n"], data["volume"]
    logbase = (np.log(prior) + power * np.log(17.0 / vol)).astype("f4")
    rng = np.random.RandomState(seed)
    params = initialize([x.shape[1], *width[:2]], rng) + initialize(
        [2 * width[1], *width[2:], 1], rng
    )
    m, v, avg = [[np.zeros_like(p) for p in params] for _ in range(3)]
    snapshots = 0
    t = 0

    def serve(ix, theta):
        output = np.empty(len(ix), dtype="f4")
        q = 0
        for rows, atoms, ofs, belongs, w in batch_indices(n, ix, 512):
            z, _ = forward(x[atoms], theta, ofs, belongs, w)
            output[q : q + len(rows)] = np.exp(np.minimum(7, z + logbase[rows]))
            q += len(rows)
        return output

    for epoch in range(1, epochs + 1):
        progress = (epoch - 1) / epochs
        rate = lr * (0.04 + 0.48 * (1.0 + np.cos(np.pi * progress)))
        for rows, atoms, ofs, belongs, weights in batch_indices(
            n, rng.permutation(tr), batch
        ):
            t += 1
            z, cache = forward(x[atoms], params, ofs, belongs, weights)
            ln = z + logbase[rows]
            actual = y[rows].astype("f4")
            smoothness = 0.018 + 0.15 * (1 - progress) ** 2
            if objective == "weighted":
                diff = ln - np.log(np.maximum(actual, 3.0))
                grad = (
                    diff
                    / np.hypot(diff, smoothness)
                    * np.sqrt(np.maximum(actual, 8.0) / 80)
                )
            elif objective == "raw":
                pred = np.exp(np.minimum(7, ln))
                diff = pred - actual
                grad = (pred / 80) * diff / np.hypot(diff, 70 * smoothness)
            else:
                raise ValueError(objective)
            grads = backward(grad / len(rows), cache, params, belongs, weights)
            lr_t = rate * np.sqrt(1.0 - 0.995**t) / (1.0 - 0.9**t)
            for p, a, b, g in zip(params, m, v, grads):
                a *= 0.9
                a += 0.1 * g
                b *= 0.995
                b += 0.005 * g * g
                p *= 1 - rate * 0.023
                p -= lr_t * a / (np.sqrt(b) + 1e-8)
        if progress > 0.82:
            snapshots += 1
            for a, p in zip(avg, params):
                a += (p - a) / snapshots

    return serve(va, avg if snapshots else params)


SETTINGS = [
    (118, 30, 1.25, 3.4, (96, 56, 48, 24), True, "weighted"),
    (730, 38, 1.10, 3.5, (80, 48, 32, 24), True, "raw"),
    (168, 24, 1.30, 3.8, (88, 64, 64, 32), False, "weighted"),
    (994, 32, 1.55, 2.8, (128, 72, 56, 24), True, "weighted"),
    (4302, 22, 1.40, 4.3, (120, 68, 48, 24), True, "weighted"),
    (5218, 29, 1.15, 3.2, (96, 60, 48, 24), False, "weighted"),
    (9255, 24, 1.60, 2.8, (144, 80, 48, 24), True, "weighted"),
    (1722, 26, 1.10, 4.5, (112, 60, 48, 32), True, "weighted"),
]


def predict(data, labels):
    train = np.arange(len(labels))
    query = np.arange(len(labels), len(data["n"]))
    preds = []
    for seed, epochs, power, scale, width, smooth, objective in SETTINGS:
        out = fit_one(
            data,
            labels,
            train,
            query,
            seed=seed,
            epochs=epochs,
            power=power,
            scale=scale,
            width=width,
            smooth=smooth,
            objective=objective,
        )
        if not np.isfinite(out).all():
            raise ValueError("Non-finite model output")
        preds.append(out)
        print("Fitted model", len(preds), "of", len(SETTINGS), flush=True)
    return np.median(preds, axis=0)
