"""Heat capacity from an extensive sum over local atomic environments."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from ase.data import atomic_numbers, atomic_masses, covalent_radii

# Period and group by atomic number, counting the f block as group three.
PERIOD = np.repeat(np.arange(1, 8), [2, 8, 8, 18, 18, 32, 32])
GROUP = np.array(
    [1, 18]
    + [1, 2, 13, 14, 15, 16, 17, 18] * 2
    + list(range(1, 19)) * 2
    + ([1, 2] + [3] * 15 + list(range(4, 19))) * 2
)
Z = np.array(list(range(1, 119)) + [1, 1])
VALENCE = np.where(GROUP > 12, GROUP - 10, GROUP)
assert len(GROUP) == len(PERIOD) == 118
RARE = (np.arange(1, 119) >= 57) & (np.arange(1, 119) <= 71)
BLOCK = np.where(RARE, 4, np.where(GROUP > 12, 2, np.where(GROUP < 3, 1, 3)))


def structure(item, k=24):
    nums = np.asarray([atomic_numbers[t] for t in item["elements"]], dtype="i4")
    cell = np.ascontiguousarray(item["lattice"], dtype=float)
    inv = np.linalg.inv(cell)
    coords = np.asarray(item["coords"], dtype=float)
    frac = np.remainder(coords @ inv if item["cartesian"] else coords, 1.0)
    center = frac @ cell
    # An offset outside [-b,b] in fractional axis i has a Cartesian length
    # of at least b / ||inv[:,i]|| after both positions have been wrapped.
    b = np.full(3, 1 if len(nums) > 2 else 2)
    for _ in range(6):
        box = np.indices(2 * b + 1).reshape(3, -1).T - b
        where = box @ cell
        cloud = (where[:, None, :] + center[None, :, :]).reshape(-1, 3)
        d = cdist(center, cloud)
        d[d < 1.0e-7] = 1.0e10
        nearest = np.argsort(d, kind="stable", axis=1)[:, :k]
        row = np.arange(len(nums))[:, None]
        lengths = d[row, nearest]
        need = np.ceil((lengths.max() + 1.0e-5) * np.linalg.norm(inv, axis=0)).astype(
            int
        )
        if np.all(need <= b):
            break
        b = np.maximum(b, need)
    else:
        raise ValueError("Unable to bound periodic images")
    js = nums[nearest % len(nums)]
    # Resolve distance ties by atomic number for reproducible neighbor lists.
    order = np.lexsort((js, np.round(lengths, 7)), axis=1)
    nearest = nearest[row, order]
    lengths = d[row, nearest]
    vectors = (cloud[nearest] - center[:, None, :]) / lengths[:, :, None]
    js = nums[nearest % len(nums)]

    return nums, js, lengths, vectors


def basic(z):
    props = (
        atomic_masses[z],
        covalent_radii[z],
        GROUP[z - 1],
        PERIOD[z - 1],
        VALENCE[z - 1],
        BLOCK[z - 1],
    )
    return tuple(a.astype("f4") for a in props)


def site_features(z, j, d, u):
    m, r, g, p, v, h = basic(z)
    mj, rj, gj, pj, vj, hj = basic(j)
    invm = 16.0 / m
    norm = d / (r[:, None] + rj)
    cols = [m, r, g, p, v, h, np.log(m), np.sqrt(invm), invm, r**3, z, np.log(r)]
    cols += [d[:, i] for i in (0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 15, 19, 23)]
    cols += [
        norm.min(axis=1),
        norm.mean(axis=1),
        np.mean(d[:, :4], axis=1),
        d[:, 0] / r,
        d[:, 0] / d[:, 5],
    ]
    k = 2.25 / d
    proximity = np.clip(norm, 0.5, 2.0)
    for power in [2.0, 4.0, 7.0]:
        stiffness = (k**power).sum(axis=1)
        energy = stiffness * invm
        cols += [
            stiffness,
            energy,
            np.log1p(energy),
            energy / (energy + 20.0),
            (2.25 / d[:, 0]) ** power * invm,
        ]
    for weight in [
        np.exp(-8.0 * (proximity - 1.0)),
        np.exp(-4.0 * (d - d[:, :1])),
        k**6,
    ]:
        wsum = weight.sum(axis=1)
        weights = weight / wsum[:, None]
        energetic = wsum * invm
        effective = 1.0 / np.sum(weights**2, axis=1)
        cols += [wsum, effective, energetic, np.log1p(energetic)]

        def weighted(x):
            return np.sum(weights * x, axis=1)

        average = weighted(d)
        cols += [
            average,
            np.sqrt(weighted((d - average[:, None]) ** 2)),
            weighted(norm),
        ]
        for other, own in [
            (np.log(mj), np.log(m)),
            (rj, r),
            (gj, g),
            (vj, v),
            (pj, p),
            (hj, h),
        ]:
            cols += [weighted(other), weighted(abs(other - own[:, None]))]
        cols += [
            weighted(j == z[:, None]),
            weighted(16.0 / mj),
            weighted((rj / r[:, None]) ** 2),
        ]
        vector = np.einsum("ij,ijk->ik", weights, u)
        tensor = np.einsum("ij,ijk,ijl->ikl", weights, u, u)
        eigen = np.linalg.eigvalsh(tensor)
        cols += [np.sum(vector**2, axis=1), eigen[:, 0], eigen[:, 2]]
        for strength in [2.0, 15.0]:
            angular = np.maximum(eigen, 0.0) * energetic[:, None]
            cols += [np.mean(angular / (angular + strength), axis=1)]
    result = np.column_stack(cols).astype("f4")
    assert np.isfinite(result).all()
    return result


LIMIT = 24.943387854


def design(f, site, train, plain=False):
    mask = np.isin(site, train)
    # Leave all normalization statistics independent of validation and test.
    ft = f[mask].astype(float)
    mean = ft.mean(axis=0)
    scale = ft.std(axis=0)
    xs = ((f - mean) / np.maximum(scale, 1.0e-5)).astype("f4")
    if plain:
        xs = np.clip(xs, -5.0, 5.0)
    else:
        xs = np.arcsinh(xs)
    z = f[:, 10].astype(int)
    element = np.eye(119, dtype="f4")[z]
    xs = np.column_stack((xs, element * 4.0))
    return xs[:, np.ptp(xs[mask], axis=0) > 0].copy(order="C")


def make_batches(x, site, n0, prior, ix, batch=160):
    counts = np.bincount(site)
    start = np.r_[0, np.cumsum(counts)]
    for k in range(0, len(ix), batch):
        query = ix[k : k + batch]
        n = counts[query]
        offsets = np.cumsum(n) - n
        idsite = np.repeat(np.arange(len(n)), n)
        atom = (start[query] - offsets)[idsite] + np.arange(n.sum())
        weight = (n0[query] / n).astype("f4")
        yield query, x[atom], prior[atom], offsets, idsite, weight


def setup(widths, rng):
    params = []
    for i, j in zip(widths, widths[1:]):
        w = rng.normal(size=(i, j)).astype("f4") * np.sqrt(
            1.4 / i if j > 1 else 0.08 / i
        )
        b = np.zeros(j, dtype="f4")
        params.extend([w, b])
    return params


def forward(x, prior, offsets, weight, params):
    layers = []
    for w, b in zip(params[:-2:2], params[1:-2:2]):
        v = x @ w + b
        h = expit(v)
        layers.append((x, h, v))
        x = v * h
    layers.append((x, None, None))
    logits = (x @ params[-2] + params[-1]).ravel() + prior
    fraction = expit(logits)
    pred = LIMIT * weight * np.add.reduceat(1.0 - fraction, offsets)
    return pred, fraction, layers


def back(delta, fraction, layers, params):
    grad = [None] * len(params)
    d = (-LIMIT * fraction * (1.0 - fraction) * delta)[:, None].astype("f4")
    for i in range(len(layers) - 1, -1, -1):
        x, h, v = layers[i]
        if h is not None:
            d *= h * (1.0 + v * (1.0 - h))
        grad[2 * i] = x.T @ d
        grad[2 * i + 1] = d.sum(axis=0)
        if i:
            d = d @ params[2 * i].T
    return grad


def optimize(
    f,
    site,
    n0,
    y,
    train,
    query,
    seed=31,
    epochs=95,
    width=(80, 48, 24),
    lr=0.003,
    batch=160,
    plain=False,
    power=0.65,
    decay=0.025,
):
    rng = np.random.RandomState(seed)
    x = design(f, site, train, plain)
    mass = f[:, 0]
    length = f[:, 12]
    prior = (np.log(3.2 / mass) + 2.3 * np.log(2.3 / length)).astype("f4")
    params = setup([x.shape[1], *width, 1], rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    last = [np.zeros_like(p) for p in params]
    t = 0

    def evaluate(q, ps):
        return np.concatenate(
            [
                forward(xi, pi, ofs, w, ps)[0]
                for _, xi, pi, ofs, _, w in make_batches(x, site, n0, prior, q, 512)
            ]
        )

    count = 0
    for epoch in range(1, epochs + 1):
        frac = (epoch - 1) / epochs
        rate = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        for q, xi, pi, ofs, ix, w in make_batches(
            x, site, n0, prior, rng.permutation(train), batch
        ):
            t += 1
            pred, local, layers = forward(xi, pi, ofs, w, params)
            residual = pred - y[q]
            scale = n0[q] ** power
            # A smooth absolute loss, annealed over the course of training.
            delta = residual / np.hypot(residual, scale * (0.04 + 0.1 * (1.0 - frac)))
            delta *= (w / scale) / len(q)
            grads = back(delta[ix], local, layers, params)
            lr_t = rate * np.sqrt(1.0 - 0.995**t) / (1.0 - 0.9**t)
            for param, a, b, g in zip(params, m, v, grads):
                a *= 0.9
                a += 0.1 * g
                b *= 0.995
                b += 0.005 * g * g
                param *= 1.0 - rate * decay
                param -= lr_t * a / (np.sqrt(b) + 1.0e-8)
        if frac >= 0.82:
            count += 1
            for avg, param in zip(last, params):
                avg += (param - avg) / count

    return evaluate(query, last if count else params)
