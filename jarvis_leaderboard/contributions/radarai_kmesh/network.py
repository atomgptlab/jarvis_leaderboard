"""Small network for the log length with a robust training loss."""

import numpy as np
from scipy.special import expit


def transform(x, cut):
    train = x[:cut].astype(float)
    mu = train.mean(axis=0)
    sigma = train.std(axis=0)
    cols = sigma > 1.0e-5
    values = np.arcsinh((x[:, cols] - mu[cols]) / sigma[cols]).astype("f4")
    scale = np.maximum(0.28, values[:cut].std(axis=0))
    return np.ascontiguousarray(values / scale)


def optimize(
    x,
    y,
    cut,
    widths=(128, 72, 32),
    epochs=70,
    lr=0.002,
    seed=486,
    rate=0.18,
    batch=320,
    delta=0.16,
    decay=0.01,
):
    f = transform(x, cut)
    rng = np.random.RandomState(seed)
    mean = np.log(y[:cut]).mean()
    target = (np.log(y[:cut]) - mean).astype("f4")
    v = [f.shape[1], *widths, 1]
    params = []
    for i, j in zip(v, v[1:]):
        w = rng.normal(size=(i, j)).astype("f4") * np.sqrt((0.2 if j == 1 else 1.3) / i)
        params.extend([w, np.zeros(j, dtype="f4")])
    m = [np.zeros_like(u) for u in params]
    b = [np.zeros_like(u) for u in params]
    ema = [p.copy() for p in params]

    def forward(data, ps, training):
        layers = []
        for k in range(0, len(ps) - 2, 2):
            z = data @ ps[k] + ps[k + 1]
            s = expit(z)
            mask = (
                (rng.random_sample(z.shape) >= rate).astype("f4") / (1.0 - rate)
                if training
                else 1.0
            )
            layers.append((data, s * (1.0 + z * (1.0 - s)) * mask))
            data = z * s * mask
        layers.append((data, 1.0))
        return (data @ ps[-2] + ps[-1]).ravel(), layers

    def estimate(params):
        p, _ = forward(f[cut:], params, False)
        return np.exp(p.astype(float) + mean)

    t = 0
    for epoch in range(1, 21):
        order = rng.permutation(cut)
        learn = lr * (0.06 + 0.94 * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / epochs)))
        for r in range(0, cut, batch):
            q = order[r : r + batch]
            t += 1
            p, layers = forward(f[q], params, True)
            residual = p - target[q]
            d = (residual / np.hypot(residual, delta) / len(q))[:, None]
            eta = learn * np.sqrt(1.0 - 0.996**t) / (1.0 - 0.9**t)
            for k in range(len(layers) - 1, -1, -1):
                xi, activation = layers[k]
                d *= activation
                grads = [xi.T @ d, d.sum(axis=0)]
                if k:
                    d = d @ params[2 * k].T
                for j, grad in enumerate(grads, 2 * k):
                    m[j] *= 0.9
                    m[j] += 0.1 * grad
                    b[j] *= 0.996
                    b[j] += 0.004 * grad * grad
                    params[j] *= 1.0 - learn * decay
                    params[j] -= eta * m[j] / (np.sqrt(b[j]) + 1.0e-8)
                    ema[j] += (params[j] - ema[j]) * max(0.008, 1.0 / t)

    return estimate(ema)
