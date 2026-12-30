"""Unit-cell, composition and short-range geometry descriptors."""

from collections import Counter
from itertools import product
from math import gcd

import numpy as np

ELEMENTS = [
    "AtomicWeight",
    "Column",
    "CovalentRadius",
    "Electronegativity",
    "MeltingT",
    "MendeleevNumber",
    "NsValence",
    "NpValence",
    "NdValence",
    "NfValence",
    "Number",
    "Row",
    "NUnfilled",
]
IMAGES = np.array(list(product([-1, 0, 1], repeat=3)))


def periodic_table(magpie):
    raw = {k: np.array([v[s] for s in ELEMENTS], float) for k, v in magpie.items()}
    vals = np.array(list(raw.values()))
    fallback = np.nanmedian(np.where(vals >= 0, vals, np.nan), axis=0)
    output = {}
    for k, v in raw.items():
        v = np.where(v >= 0, v, fallback)
        mass = v[0]
        r = v[2] / 100
        output[k] = np.r_[
            v,
            mass**-0.5,
            1 / mass,
            r**3,
            np.sqrt(v[4] / mass),
            1 / np.sqrt(r**3 * mass),
            v[4] / mass,
            1 / (r**2 * mass),
            v[3] / r,
        ]
    return output


def summarize(x):
    return np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0)])


def geometry(a, elem, volume):
    n = len(elem)
    lat = np.array(a["lattice_mat"])
    pos = np.asarray(a["coords"])
    frac = pos @ np.linalg.inv(lat) if a["cartesian"] else pos
    pairs = []
    shifts = IMAGES @ lat
    for l in range(0, n, 32):
        dif = frac[l : l + 32, None, :] - frac[None, :, :]
        dx = (dif - np.round(dif)) @ lat
        dv = dx[:, :, None, :] + shifts
        d2 = np.einsum("ijkl,ijkl->ijk", dv, dv)
        d2[d2 < 1.0e-9] = 1e8
        a2 = d2.reshape(len(dx), -1)
        near = np.argsort(a2, axis=1)[:, :12]
        lengths = np.sqrt(np.take_along_axis(a2, near, axis=1))
        pairs.append((lengths, near // 27))
    dist = np.vstack([q[0] for q in pairs])
    ij = np.vstack([q[1] for q in pairs])
    mass = elem[:, 0]
    rad = elem[:, 2] / 100
    chi = elem[:, 3]
    stretch = dist / (rad[:, None] + rad[ij])
    paired = np.abs(chi[:, None] - chi[ij])
    nearest = dist[:, 0, None]
    rel = dist / nearest
    cn = (rel <= 1.2).sum(1)
    weight = np.exp(-5 * np.maximum(0.0, rel - 1))
    th = np.sqrt((weight * (1 + paired) / (dist**3)).sum(1) / mass)
    density = mass.mean() / volume
    z = np.c_[
        dist[:, 0],
        dist[:, 1],
        dist[:, 3],
        dist[:, 5],
        dist[:, -1],
        dist.mean(1),
        dist.std(1),
        stretch.min(1),
        stretch.mean(1),
        cn,
        weight.sum(1),
        paired.mean(1),
        (weight * paired).sum(1) / (weight.sum(1) + 1e-9),
        th,
        th**2,
        1 / (mass * dist[:, 0] ** 3),
        np.sum(1 / dist**3, axis=1) / mass,
        np.sum(weight / dist**2, axis=1) / mass,
        np.sqrt(
            np.sum((weight * (1.0 / mass[:, None] + 1.0 / mass[ij])) / dist**2, axis=1)
        ),
    ]
    return np.r_[summarize(z), density, th.mean() * volume**0.33]


def featurize(a, pt):
    atoms = a["elements"]
    n = len(atoms)
    comp = Counter(atoms)
    d = gcd(*comp.values())
    size = n // d
    e = np.array([pt[x] for x in atoms])
    lat = np.array(a["lattice_mat"])
    vol = abs(np.linalg.det(lat))
    volume = vol / n
    lengths = np.linalg.norm(lat, axis=1)
    inv = np.linalg.inv(lat)
    recip = np.linalg.norm(inv, axis=0)
    cos = (lat @ lat.T) / np.outer(lengths, lengths)
    angles = np.abs(cos[np.triu_indices(3, 1)])
    mass = e[:, 0]
    rad = e[:, 2] / 100
    weights = np.array(list(comp.values()), float) / n
    compfeat = np.r_[
        size,
        n,
        d,
        len(comp),
        weights.max(),
        weights.min(),
        np.sum(weights**2),
        np.sum(np.sqrt(weights)),
        np.sum(weights * np.log(weights)),
        volume,
        vol,
        volume * size,
        mass.mean() / volume,
        np.mean(rad**3) / volume,
        (np.mean(mass**-0.5) / volume),
        np.mean(1 / mass) / volume,
        np.mean(e[:, 4] / mass) / volume,
        *np.sort(lengths),
        *np.sort(recip),
        *np.sort(angles),
        np.linalg.norm(recip),
        vol / np.prod(lengths),
        np.std(lengths),
        np.min(lengths) / np.max(lengths),
        np.log(vol) / np.log(n + 1),
    ]
    atomsum = np.bincount(e[:, 10].astype(int), minlength=120) / n
    return np.r_[compfeat, summarize(e), geometry(a, e, volume), atomsum]


def exact_structure(a):
    lat = tuple(np.rint(np.asarray(a["lattice_mat"]).ravel() * 1e6).astype(int))
    xyz = tuple(
        sorted(
            (s, *np.rint(np.array(p) * 1e6).astype(int))
            for s, p in zip(a["elements"], a["coords"])
        )
    )
    return lat, xyz
