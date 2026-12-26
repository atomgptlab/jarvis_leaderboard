"""Robust regression on frozen branch predictions followed by train-only retrieval."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

# s and r are two random initializations of the same four joint architectures.
NAMES = ["s401", "s402", "s501", "s502", "r401", "r402", "r501", "r502"]


def blocks(d):
    """Columns are grouped by output head, in network order."""
    return [
        d[[j + "_" + key for j in NAMES]].values
        for key in ["energy", "prob", "gap", "positive"]
    ]


def gap_blends(d):
    """Form gap estimates using positive-gap probability, direct and conditional heads."""
    _, p, g, a = blocks(d)
    w = np.array([1, 2, 2, 1, 1, 2, 2, 1]) / 12

    def branch(b, n, lo=0.60, hi=0.70):
        s, t = [n + k for k in ["prob", "gap"]]

        def mix(u, k):
            return 0.95 * (u[:, b] @ (2 * w[b])) + 0.05 * d[k].values

        q = mix(p, s)
        return np.where(q < lo, 0, np.where(q < hi, mix(g, t), mix(a, n + "positive")))

    old = branch(slice(4), "tree_")
    new = branch(slice(4, 8), "new_")
    pr, di, po = p @ w, g @ w, a @ w
    return {
        "avg": (old + new) / 2,
        "soft": di * expit((pr - 0.56) * 20),
        "hard": np.where(pr < 0.60, 0, np.where(pr < 0.75, di, po)),
        "new": new,
        "old": old,
        "direct": di,
        "hinge": np.minimum(di, po) * np.clip((pr - 0.42) / 0.23, 0, 1),
    }


def design(d, task, level):
    """Return the fixed center and the residual regression features.

    Feature scaling matters because the residual weights have an L2 penalty.
    Each level adds a block to the smaller design used for ablation.
    """
    e, p, g, a = blocks(d)
    pair = (e[:, :4] + e[:, 4:]) / 2
    spread = e.std(axis=1)
    sd = spread.clip(0.003, 0.16)
    mu = e.mean(axis=1)
    # Use a fixed center for energy to avoid fitting the input itself on validation rows.
    e0 = 0.7 * mu + 0.3 * d.specialist.values
    w = np.array([1, 2, 2, 1, 1, 2, 2, 1]) / 12
    pr, di, po = p @ w, g @ w, a @ w
    o = np.ones(len(p))
    if task == "energy":
        center = e0
        x = [*(pair - mu[:, None]).T, d.specialist.values - mu]
        if level >= 1:
            x.extend(
                [
                    o * 0.02,
                    spread,
                    np.maximum(0, spread - 0.035),
                    (d.v2_energy.values - center).clip(-0.25, 0.25) * 0.25,
                ]
            )
        if level >= 2:
            x.extend(
                [
                    np.maximum(0, spread - 0.07),
                    sd * (mu > 0),
                    sd * (mu < -0.9),
                    sd * (pr > 0.5),
                    sd * d.unit_cell_odd.values,
                    sd * np.log(d.sites.values / 8).clip(-2, 2),
                    sd * (d.n_elements.values == 2),
                    sd * d.ionic.values,
                    sd * d.seen.values,
                    (center - np.median(e, axis=1)),
                    (spread / 0.05).clip(0, 3) * (mu - d.specialist.values),
                ]
            )
        if level >= 3:
            x.extend(
                [
                    sd * d[k].values.astype(float)
                    for k in [
                        "charge",
                        "atomic",
                        "var_d",
                        "mag",
                        "pack",
                        "missing",
                        "d_frac",
                        "f_frac",
                    ]
                ]
            )
            x.extend(
                [
                    sd * (d.spg.values > 190),
                    sd * (d.n_elements.values == 1),
                    sd * (pr < 0.01),
                    sd * p.std(1),
                    *(0.5 * (e[:, :4] - e[:, 4:])).T,
                    *((pair - mu[:, None]) * (sd[:, None] / 0.05)).T,
                ]
            )
    else:
        q = gap_blends(d)
        center = q["avg"]
        ad = (a + g) / 2
        mad = np.std(ad, axis=1)
        x = [
            q["hard"] - center,
            q["soft"] - center,
            q["hinge"] - center,
            0.5 * (np.median(ad, axis=1) - di),
            po - di,
            *(ad[:, :4] + ad[:, 4:] - 2 * ad.mean(1)[:, None]).T,
        ]
        if level >= 1:
            x.extend(
                [
                    o * 0.15,
                    di * 0.10,
                    mad,
                    pr * 0.25,
                    p.std(1),
                    np.clip((d.new_gap.values - di), -0.5, 0.5),
                    np.abs(po - di),
                    np.median(g, axis=1) - di,
                    di * (1 - pr),
                ]
            )
        if level >= 2:
            x.extend(
                [
                    mad * pr,
                    di * (1 - pr) ** 2,
                    pr * (1 - pr),
                    d.unit_cell_odd.values * 0.12,
                    d.charge.values * 0.12,
                    p.std(1) * po,
                    di * g.std(1) * 0.2,
                    mad * (di < 0.4),
                    g.std(1) - a.std(1),
                    *(ad[:, :4] - ad[:, 4:]).T,
                ]
            )
    return center, np.nan_to_num(np.column_stack(x))


def fit_mae(base, X, y, alpha, task):
    # Pseudo-Huber approximation to least absolute deviations with L2 shrinkage.
    resid = y - base
    smooth = 0.0006 if task == "energy" else 0.002

    def loss(w):
        err = X @ w - resid
        val = np.sqrt(err**2 + smooth**2)
        return val.mean() + alpha * (w @ w), X.T @ (err / val) / len(
            err
        ) + 2 * alpha * w

    fit = minimize(
        loss,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def kernel(d, task, center, bandwidth, agreement):
    # Agreement guards against polymorphs or different electronic states of near twins.
    delta = np.nan_to_num(d["nn_" + task].values - center)
    dist = d.dist.fillna(1).values
    r = dist / bandwidth
    weight = 1 / (
        1 + r**3 + (np.abs(delta) / agreement) ** 3 * np.minimum(1, r * 2 + 0.04)
    )
    weight = np.where((r < 5) & d.seen.values, weight, 0)
    return center + weight * delta, weight
