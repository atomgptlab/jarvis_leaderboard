"""Interpretable layer-count and termination model for MXene data."""

from collections import Counter

import numpy as np
from coreg import delta, expdist

metals = ["Sc Ti V Cr Mn", "Y Zr Nb Mo Tc", "La Hf Ta W Re"]
grid = {x: (i, j) for i, row in enumerate(metals) for j, x in enumerate(row.split())}


def variables(a):
    c = Counter(a["elements"])
    (m,) = [k for k in c if k in grid]
    n = c["C"] + c["N"]
    assert c[m] == n + 1 and n in (1, 2, 3)
    x = int(c["N"] > 0)
    term = 3 if c["H"] else 2 if c["O"] else 1 if c["F"] else 0
    assert a["cartesian"]
    pos = np.array(a["coords"])
    z = pos[:, 2]
    el = np.array(a["elements"])
    metal = np.sort(z[el == m])
    mid = np.sort(z[(el == "C") | (el == "N")])
    tpos = np.sort(z[(el == "F") | (el == "O")])
    h = np.sort(z[el == "H"])
    length = np.linalg.norm(a["lattice_mat"][0])
    l = (metal[-1] - metal[0]) / n
    boundary = 0.5 * ((mid[0] - metal[0]) + (metal[-1] - mid[-1]))
    void = 0.5 * ((metal[0] - tpos[0]) + (tpos[-1] - metal[-1])) if tpos.size else 0
    hydroxyl = 0.5 * ((tpos[0] - h[0]) + (h[-1] - tpos[-1])) if h.size else 0
    mod = boundary - l / 2
    geom = [
        length - 3.1,
        l - 2.3,
        boundary - 1.2,
        mod,
        void - 1.3 * (term > 0),
        hydroxyl - 0.95 * (term == 3),
    ]
    i, j = grid[m]
    return i, j, n, x, term, len(el), geom


def feature_grams(items, geo=True):
    vals = list(map(variables, items))
    i, j, n, x, t, l, a = map(np.asarray, zip(*vals))
    A = np.ones((len(l), len(l)))
    M = delta(i) * delta(j)
    G = delta(j)
    P = delta(i)
    X = delta(x)
    T = delta(t)
    S = delta((t == 1) | (t == 3))
    N = delta(n)
    B = np.outer(n, n)
    Q = np.outer(1 / n, 1 / n)
    K = delta(t == 0)
    D = np.exp(
        -0.28 * np.subtract.outer(i, i) ** 2 - 0.53 * np.subtract.outer(j, j) ** 2
    )
    mats = {
        "constant": A,
        "metal": M,
        "group": G,
        "period": P,
        "x": X,
        "t": T,
        "n": N,
        "bulk": B,
        "inv": Q,
        "bulkmetal": B * M,
        "bulkgroup": B * G,
        "bulkX": B * X,
        "bulkT": B * T,
        "bulkmx": B * M * X,
        "bulkgx": B * G * X,
        "mx": M * X,
        "gx": G * X,
        "mt": M * T,
        "gt": G * T,
        "xt": X * T,
        "xtb": X * T * B,
        "mxt": M * X * T,
        "gxt": G * X * T,
        "mode": M * S,
        "ms": G * S,
        "phase": D * T,
        "nearsurf": M * X * Q,
        "similar": G * X * T * Q,
        "bare": M * K * X,
        "surface": G * K * X,
        "exchange": G * X * K * B,
        "xy": G * X * Q,
        "decay": M * T * Q,
        "bsurf": G * T * Q,
        "decayT": T * Q,
        "mn": M * N,
        "xn": X * N,
        "tn": T * N,
    }
    if geo:
        geo_feature = a / np.array([0.20, 0.27, 0.15, 0.07, 0.20, 0.08])
        g = geo_feature @ geo_feature.T
        me = geo_feature[:, :4] @ geo_feature[:, :4].T
        ti = geo_feature[:, 4:] @ geo_feature[:, 4:].T
        mats.update(
            geog=g,
            mgeom=me,
            tgeom=ti,
            gm=me * M,
            gm2=me * D,
            gm3=me * G,
            gt0=ti * T,
            gxt0=me * X * T,
            gmxt=me * G * X,
            geomall=g * G * T,
            ges=me**2,
            gb=me * B,
            shape=expdist(g, 2.0),
            shape2=expdist(me, 1.3) * D,
            change=ti * G * T,
            curve=ti**2,
        )
        for j in range(a.shape[1]):
            mats["z" + str(j)] = np.outer(a[:, j], a[:, j])
    return mats, l


# Local pair summaries from the relaxed structure


def layers(atoms):
    el = np.array(atoms["elements"])
    pos = np.array(atoms["coords"])
    mat = np.array(atoms["lattice_mat"])
    assert atoms["cartesian"]
    shifts = (
        np.array([[u, v, 0.0] for u in (-2, -1, 0, 1, 2) for v in (-2, -1, 0, 1, 2)])
        @ mat
    )
    categories = np.select(
        [np.isin(el, ["C", "N"]), np.isin(el, ["O", "F"]), el == "H"],
        [1, 2, 3],
        default=0,
    )
    # Deterministic summaries of local bonds, including periodic images.

    ids = [np.flatnonzero(categories == j) for j in range(4)]
    vec = pos[:, None, None, :] - pos[None, :, None, :] + shifts
    d = np.linalg.norm(vec, axis=3)
    d[d < 1e-5] = 1e4
    x = ids[1]
    t = ids[2]
    h = ids[3]
    m = ids[0]
    out = {}
    for key, u, v, k, base in [
        ("xm", x, m, 6, 2.1),
        ("mm", m, m, 8, 3.1),
        ("tm", t, m, 3, 2.1),
        ("tx", t, x, 3, 3.0),
        ("ht", h, t, 1, 0.98),
    ]:
        stats = np.zeros(7)
        if u.size and v.size:
            near = np.sort(d[u][:, v].reshape(len(u), -1), axis=1)[:, :k]
            e = near - base
            stats = np.array(
                [
                    e.sum() / k,
                    (e**2).sum() / k,
                    e.max(),
                    e.min(),
                    e.mean(),
                    e.std(),
                    np.exp(-3 * e).mean() - 1.0,
                ]
            )
        out[key] = stats
    return out


def combined(items, version=1):
    grams, l = feature_grams(items)
    if version == 0:
        return grams, l
    vals = list(map(variables, items))
    i, j, _n, x, t, _, _a = map(np.asarray, zip(*vals))
    M = delta(i) * delta(j)
    G = delta(j)
    X = delta(x)
    T = delta(t)
    z = list(map(layers, items))
    for key in z[0]:
        f = np.array([o[key] for o in z])
        # Fixed physical units. No test-set rescaling.
        g = f / np.array([3.0, 0.65, 1.0, 1.0, 1.0, 0.24, 4.0])
        u = g @ g.T
        if version in (1, 3):
            grams[key] = u
            grams[key + "group"] = u * G
            grams[key + "metal"] = u * M
            if key in ("xm", "mm"):
                grams[key + "X"] = u * X
                grams[key + "gX"] = u * G * X
            else:
                grams[key + "T"] = u * T
                grams[key + "GT"] = u * G * T
        if version == 3:
            linear = np.outer(f[:, 0], f[:, 0])
            quadratic = np.outer(f[:, 1], f[:, 1])
            for tag, v in [("L", linear), ("Q", quadratic)]:
                grams[tag + key] = v
                grams[tag + key + "g"] = v * G
                grams[tag + key + "i"] = v * (X if key in ("xm", "mm") else T)
    return grams, l
