"""Chemical and geometric crystal descriptors, each evaluated on one crystal."""

import csv
from io import StringIO
import re
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from ase.data import atomic_numbers, atomic_masses, covalent_radii

PERIOD = np.repeat(np.arange(1, 8), [2, 8, 8, 18, 18, 32, 32])
GROUP = np.array(
    [1, 18]
    + [1, 2, 13, 14, 15, 16, 17, 18] * 2
    + list(range(1, 19)) * 2
    + ([1, 2] + [3] * 15 + list(range(4, 19))) * 2
)
VALENCE = np.where(GROUP > 12, GROUP - 10, GROUP)
RARE = np.isin(np.arange(1, 119), np.arange(57, 72))
BLOCK = np.where(RARE, 4, np.where(GROUP > 12, 2, np.where(GROUP < 3, 1, 3)))


def reference(blob):
    values = list(csv.DictReader(StringIO(blob.decode("utf-8"))))
    assert len(values) == 118 and all(
        i + 1 == int(row["AtomicNumber"]) for i, row in enumerate(values)
    )

    def field(name):
        result = np.array(
            [float(row[name]) if row[name] else np.nan for row in values], dtype="f4"
        )
        return np.where(np.isnan(result), np.nanmedian(result), result)

    en = field("Electronegativity")
    ie = field("IonizationEnergy")
    ea = field("ElectronAffinity")
    r = field("AtomicRadius") * 0.01
    mp = field("MeltingPoint")
    bp = field("BoilingPoint")
    den = field("Density")
    properties = [
        en,
        ie,
        ea,
        ie - ea,
        0.5 * (ie + ea),
        r,
        mp,
        bp,
        den,
        en**2 / r,
        1.0 / r,
    ]
    tag = np.array([v["GroupBlock"] for v in values])
    metal = np.array(
        [
            "metal" in t and t != "Nonmetal" or t in ("Lanthanide", "Actinide")
            for t in tag
        ],
        dtype="f4",
    )
    transition = np.isin(tag, ["Transition metal", "Lanthanide", "Actinide"]).astype(
        "f4"
    )
    occup = np.zeros((118, 4), "f4")
    for i, row in enumerate(values):
        for name, num in re.findall(r"\d([spdf])(\d+)", row["ElectronConfiguration"]):
            occup[i, "spdf".index(name)] = int(num)
    vacancy = np.maximum(0.0, np.array([2, 6, 10, 14], dtype="f4") - occup)
    vacancy[occup == 0] = 0
    ox = [
        np.array(
            [int(i) for i in re.findall(r"[+-]?\d+", row["OxidationStates"])] or [0],
            dtype=int,
        )
        for row in values
    ]
    properties.extend([metal, transition, metal * en, metal * ie, transition * en])
    properties.extend(occup.T)
    properties.extend(vacancy.T)
    properties.extend(
        [
            occup[:, :2].sum(axis=1),
            occup[:, :3].sum(axis=1),
            occup.sum(axis=1),
            vacancy[:, :2].sum(axis=1),
            vacancy.sum(axis=1),
        ]
    )
    properties.extend([np.asarray([get(x) for x in ox]) for get in (np.min, np.max)])
    return en, ox, properties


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
        nearest = np.argpartition(d, k - 1, axis=1)[:, :k]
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
    # Resolve distance ties by atomic number for a consistent local descriptor.
    order = np.lexsort((js, np.round(lengths, 7)), axis=1)
    nearest = nearest[row, order]
    lengths = d[row, nearest]
    vectors = (cloud[nearest] - center[:, None, :]) / lengths[:, :, None]
    js = nums[nearest % len(nums)]

    return nums, js, lengths, vectors, abs(np.linalg.det(cell)) / len(nums)


def elastic_chemistry(table):
    en, _, p = table
    group, period, val = GROUP[:118], PERIOD[:118], VALENCE[:118]
    rad = covalent_radii[1:119]
    mass = np.nan_to_num(atomic_masses[1:119])
    occup_d, vacancy_d = p[18], p[22]
    # Use the public atomic table, including outer-shell occupancy. No elastic data.
    pairs = np.where(group < 13, np.minimum(val, 12 - val), np.minimum(val, 8 - val))
    pairs = np.where(np.isin(group, [11, 12]), 2, pairs)
    bonding = np.minimum(val, 8 - np.minimum(val, 7))
    bonding = np.where(
        (group > 2) & (group < 13), np.minimum(val, 12 - val) + 0.8, bonding
    )
    occupancy = np.maximum(0, occup_d * vacancy_d)
    cols = [
        mass,
        rad,
        val,
        group,
        period,
        en,
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        p[11],
        p[12],
        occup_d,
        vacancy_d,
        occupancy,
        pairs,
        bonding,
        val / period,
        4 * np.pi * rad**3 / 3,
        p[1] / rad,
        pairs / rad,
        en / rad,
        en * rad,
        *[np.asarray(BLOCK[:118] == i, float) for i in (1, 2, 3, 4)],
    ]
    return np.column_stack(cols).astype("f4")


def neighborhood(z, j, d, u, chem, vol):
    c = chem[z]
    radius, en, bonds = chem[:, 1], chem[:, 5], chem[:, 19]
    r = radius[j] + radius[z, None]
    ratio = d / r
    polarity = abs(en[j] - en[z, None])
    relative = d / d[:, 0:1]
    similar = z[:, None] == j
    area = d**2
    f = [
        *c.T,
        np.log(vol),
        c[:, 21] / vol,
        c[:, 2] / vol,
        c[:, 18] / vol,
        d[:, 0],
        d[:, 1],
        d[:, 3],
        d[:, 5],
        d[:, 7],
        d[:, 11],
        d[:, 17],
        np.min(ratio, axis=1),
        np.max(relative[:, :8], axis=1),
    ]
    for w in (np.exp(6 * (1 - relative**2)), expit(13 * (1.18 - ratio)), (r / d) ** 5):
        density = w.sum(axis=1)
        ww = w / np.maximum(density, 1.0e-9)[:, None]

        def mean(v):
            return (ww * v).sum(axis=1)

        f.extend(
            [
                np.log1p(density),
                mean(d),
                mean(ratio),
                mean(polarity),
                mean(polarity**2),
                mean(similar),
                mean((d - mean(d)[:, None]) ** 2) ** 0.5,
                mean((ratio - mean(ratio)[:, None]) ** 2) ** 0.5,
                mean((en[j] - en[z, None]) ** 2 / area),
                mean(bonds[j] * bonds[z, None] / area),
                np.log1p((w * area).sum(axis=1) / vol),
                (ww**2).sum(axis=1),
            ]
        )
        vector = np.einsum("ij,ijk->ik", ww, u)
        moment = np.einsum("ij,ijk,ijl->ikl", ww, u, u)
        eigen = np.linalg.eigvalsh(moment)
        f.extend(
            [
                np.linalg.norm(vector, axis=1),
                eigen[:, 0],
                eigen[:, 2],
                eigen[:, 0] / np.maximum(eigen[:, 2], 1.0e-10),
            ]
        )
        for h in (1, 2, 3, 4, 5, 6, 11, 12, 17, 19):
            f.append(mean(chem[:, h][j]))
    return np.column_stack(f).astype("f4")


def features(materials, table):
    geom = [structure(item) for item in materials]
    z, j, d, u, vol = zip(*geom)
    n = np.array([len(s) for s in z], dtype=int)
    z = np.concatenate(z).astype("i2") - 1
    j = np.concatenate(j).astype("i2") - 1
    d = np.concatenate(d).astype("f4")
    u = np.concatenate(u).astype("f4")
    volume = np.array(vol, dtype=float)
    site = np.repeat(np.arange(len(n)), n).astype("i4")
    chem = elastic_chemistry(table)
    slices = [slice(k, k + 8192) for k in range(0, len(z), 8192)]
    f = np.vstack(
        [neighborhood(z[s], j[s], d[s], u[s], chem, volume[site[s]]) for s in slices]
    )
    if not np.isfinite(f).all():
        raise ValueError("Non-finite crystal descriptor")
    return dict(f=f, site=site, z=z, volume=volume, n=n)
