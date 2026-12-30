"""Elemental, lattice, orbit and nearest-neighbor descriptors."""

from collections import Counter
import csv
from io import StringIO
import re
import numpy as np
from ase.data import atomic_numbers, atomic_masses, covalent_radii
from scipy.spatial.distance import cdist
import spglib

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


def chemical(materials):
    a = np.zeros((len(materials), 118), dtype="f4")
    for i, m in enumerate(materials):
        for k, v in Counter(m["elements"]).items():
            a[i, atomic_numbers[k] - 1] = v
    n = a.sum(axis=1)
    g = np.gcd.reduce(a.astype("i4"), axis=1)
    present = a > 0
    distinct = np.count_nonzero(a, axis=1)
    f = a / n[:, None]
    entropy = -(f * np.log(np.maximum(f, 1.0e-9))).sum(axis=1)
    Z = np.arange(1, 119)
    core = PERIOD[:118]
    group = GROUP[:118]
    val = VALENCE[:118]
    block = BLOCK[:118]
    mass = np.nan_to_num(atomic_masses[1:119])
    r = covalent_radii[1:119]
    nmetal = np.isin(Z, [1, 2, 6, 7, 8, 9, 10, 15, 16, 17, 18, 34, 35, 36, 53, 54])
    neg = np.maximum(18 - group, 0) * (group >= 14)
    pos = np.where(group <= 12, group, group - 10)
    redox = np.select([group == 11, group == 12, group > 12], [1, 2, group - 10], group)
    approximate = np.where(group >= 15, group - 18, np.minimum(redox, 3))
    cols = [n, g, n / g, distinct, entropy, np.sort(f, axis=1)[:, -5:], f]
    for p in [
        Z,
        group,
        core,
        val,
        block,
        mass,
        r,
        1.0 / r,
        r**3,
        np.sqrt(mass),
        group / r,
        nmetal,
        (block == 3),
        (block == 4),
        (group <= 2),
        (group >= 16),
        neg,
        pos,
        redox,
        approximate,
    ]:
        p = np.array(p, dtype="f4")
        avg = f @ p
        low = np.where(present, p, np.inf).min(axis=1)
        high = np.where(present, p, -np.inf).max(axis=1)
        cols.extend(
            [
                avg,
                low,
                high,
                high - low,
                np.sqrt(np.maximum(f @ (p**2) - avg**2, 0.0)),
                a @ p,
            ]
        )
    for values, size in ((group, 18), (core, 7), (block, 4)):
        hot = values[:, None] == np.arange(1, size + 1)
        cols.extend([f @ hot, a @ hot])
    for p in [
        Z,
        val,
        np.where(group > 12, group - 10, np.minimum(group, 3)),
        approximate,
    ]:
        cols.extend([(a @ p) % k for k in (2, 4, 8)])
        cols.append(np.abs(f @ p))
    xx = np.column_stack(cols)
    return xx.astype("f4"), n, a


def cell(materials, n, a):
    lattice = np.asarray([item["lattice"] for item in materials])
    reciprocal = np.linalg.inv(lattice).transpose(0, 2, 1)
    volume = np.abs(np.linalg.det(lattice))
    r = covalent_radii[1:119]
    m = np.nan_to_num(atomic_masses[1:119])
    z = np.arange(1, 119)
    cols = [
        volume,
        volume / n,
        volume ** (1 / 3),
        a @ m / volume,
        a @ (r**3) / volume,
        a @ z / volume,
        a @ VALENCE[:118] / volume,
    ]
    for mat in (lattice, reciprocal):
        lengths = np.linalg.norm(mat, axis=2)
        unit = mat / lengths[:, :, None]
        cos = np.sum(unit * np.roll(unit, 1, axis=1), axis=2)
        ordered = np.sort(lengths, axis=1)
        cols.extend(
            [
                lengths,
                cos,
                np.sort(abs(cos), axis=1),
                ordered,
                ordered[:, 0] / ordered[:, 2],
                ordered[:, 1] / ordered[:, 2],
                ordered[:, 0] / ordered[:, 1],
                np.prod(lengths, axis=1),
                np.sum(lengths, axis=1),
            ]
        )
        s = np.linalg.svd(mat, compute_uv=False)
        cols.extend([s, s[:, 0] / s[:, 2]])
    return np.column_stack(cols).astype("f4")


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


def ionic_values(a, table):
    en, ox, props = table
    n = a.sum(axis=1)
    f = a / n[:, None]
    present = a > 0
    cols = []
    for values in props:
        values = values.astype("f4")
        mean = f @ values
        centered = values - mean[:, None]
        low = np.where(present, values, np.inf).min(axis=1)
        high = np.where(present, values, -np.inf).max(axis=1)
        cols.extend([low, high, high - low, mean, (f * abs(centered)).sum(axis=1)])
    sg = GROUP[:118]
    neg = np.minimum(0.0, sg - 18) * (sg >= 13)
    fractions = np.zeros((len(a), 19), dtype="f4")
    for i, row in enumerate(a):
        at = np.flatnonzero(row)
        order = at[np.argsort(en[at])]
        anion = order[-1]
        accept = en[anion]
        cnt = a[i, at]
        composition = cnt.astype(int) // np.gcd.reduce(cnt.astype(int))
        # Combine possible integral oxidation states, penalizing transfer
        # toward the less electronegative member.
        charges = np.array([0], int)
        penalty = np.array([0.0])
        for idx, c in zip(at, composition):
            states = ox[idx]
            preference = (states < 0) * (accept - en[idx]) + (states > 0) * (
                en[idx] - en[order[0]]
            )
            q = (charges[:, None] + states[None, :] * c).ravel()
            v = (penalty[:, None] + preference[None, :] * c).ravel()
            if len(q) > 300:
                charges, rev = np.unique(q, return_inverse=True)
                penalty = np.full(len(charges), np.inf)
                np.minimum.at(penalty, rev, v)
            else:
                charges, penalty = q, v
        least = np.abs(charges)
        val = VALENCE[at]
        shell = sg[at]
        bits = []
        for limit in (0.1, 0.35, 0.7):
            take = (en[at] >= accept - limit) & (shell >= 13)
            treated = np.where(take, neg[at], np.minimum(val, 3))
            difference = treated @ composition
            bits.extend([float(difference), abs(difference) / composition.sum()])
        balance = (val @ composition) % 8
        raw = composition @ (np.arange(1, 119)[at])
        fractions[i] = [
            accept,
            en[order[0]],
            accept - en[order[0]],
            least.min(),
            np.mean(least == 0),
            np.min(least + penalty) / composition.sum(),
            composition.sum(),
            sg[anion],
            val @ composition,
            raw % 2,
            min(balance, 8 - balance),
            np.max(np.abs(charges)),
            np.min(penalty[least == least.min()]),
            *bits,
        ]
    return np.column_stack([*cols, fractions]).astype("f4")


def symmetry(item):
    axes = np.asarray(item["lattice"], dtype=float)
    cu = np.asarray(item["coords"], dtype=float)
    frac = np.remainder(cu @ np.linalg.inv(axes) if item["cartesian"] else cu, 1.0)
    z = np.asarray([atomic_numbers[t] for t in item["elements"]], dtype=int)
    result = spglib.get_symmetry_dataset(
        (axes, frac, z), symprec=0.04, angle_tolerance=3.0
    )
    n = len(z)
    if result is None:
        return np.zeros(37)
    count = np.bincount(result.equivalent_atoms)
    indices = np.flatnonzero(count)
    occupied = count[indices]
    mult = np.bincount(result.mapping_to_primitive)
    q = z[indices] - 1
    cell = np.asarray(result.std_lattice)
    lengths = np.linalg.norm(cell, axis=1)
    top = np.sort(occupied)
    wy = np.asarray([ord(s[0]) - ord("a") for s in result.wyckoffs])
    coord = np.asarray(result.translations, dtype=float)
    a = [
        result.number,
        result.hall_number,
        len(result.rotations),
        len(set(result.site_symmetry_symbols)),
        len(occupied),
        n / len(occupied),
        len(occupied) / len(np.unique(z)),
        int(np.any(np.all(result.rotations == -np.eye(3), axis=(1, 2)))),
        len(result.std_types),
        len(mult),
        mult.max(),
        np.sum(np.linalg.norm(coord, axis=1) < 1.0e-4),
        len(set(result.wyckoffs)),
        wy.min(),
        wy.max(),
        wy.mean(),
        wy.std(),
        np.mean(top),
        np.std(top),
        top[0],
        top[-1],
        top[-1] / top[0],
        lengths.min(),
        lengths.max(),
        lengths.max() / lengths.min(),
        lengths.mean(),
        abs(np.linalg.det(cell)),
    ]
    for vec in (GROUP[:118], VALENCE[:118]):
        val = vec[q]
        a.extend(
            [
                val.mean(),
                val.std(),
                val[np.argmax(occupied)],
                val[np.argmin(occupied)],
                val @ occupied,
            ]
        )
    assert len(a) == 37
    return np.array(a, dtype="f4")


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
    # Resolve distance ties by atomic number for a consistent site descriptor.
    order = np.lexsort((js, np.round(lengths, 7)), axis=1)
    nearest = nearest[row, order]
    lengths = d[row, nearest]
    vectors = (cloud[nearest] - center[:, None, :]) / lengths[:, :, None]
    js = nums[nearest % len(nums)]

    return nums, js, lengths, vectors


def aggregate(features, site, n):
    st = np.r_[0, np.where(np.diff(site) != 0)[0] + 1]
    assert np.all(np.diff(np.r_[st, len(site)]) == n)

    def add(x):
        return np.add.reduceat(x, st, axis=0)

    mean = add(features) / n[:, None]
    stdev = np.sqrt(add((features - mean[site]) ** 2) / n[:, None])
    low = np.minimum.reduceat(features, st, axis=0)
    high = np.maximum.reduceat(features, st, axis=0)
    return np.column_stack([mean, stdev, low, high]).astype("f4")


def contacts(materials, props):
    en, _, values = props
    metal, transition = values[11:13]
    env = [structure(item, k=24) for item in materials]
    z, j, d, u = [np.concatenate(ch) for ch in zip(*env)]
    d = d.astype("f4")
    u = u.astype("f4")
    ratio = (covalent_radii[z, None] + covalent_radii[j]) / d
    same = z[:, None] == j
    delta = abs(en[z - 1, None] - en[j - 1])
    pol = 1.0 - np.exp(-(delta**2) * 0.25)
    transition_pair = transition[j - 1] * transition[z - 1, None]
    conductive = metal[z - 1, None] * metal[j - 1]
    x = [
        d[:, 0],
        np.maximum(0.0, 1.0 - d[:, 0] / d[:, 3]),
        ratio.max(axis=1),
        np.hypot(d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]),
        d[:, 11] - d[:, 0],
        d[:, 23] / d[:, 0],
    ]
    for w in [
        np.exp(-4.0 * (d - d[:, :1])),
        1.0 / (1.0 + np.exp(np.clip(24.0 * (0.89 - ratio), -30, 30))),
    ]:
        total = w.sum(axis=1)
        weights = w / np.maximum(total[:, None], 1.0e-10)

        def avg(f):
            return (f * weights).sum(axis=1)

        x.extend(
            [
                total,
                avg(delta),
                avg(pol),
                avg(same),
                avg(conductive),
                avg(transition_pair),
                avg(ratio),
                avg(d),
                avg((d - avg(d)[:, None]) ** 2),
                avg(abs(VALENCE[j - 1] - VALENCE[z - 1, None])),
                avg(abs(GROUP[j - 1] - GROUP[z - 1, None])),
                avg(en[j - 1]),
                avg(abs(en[j - 1] - avg(en[j - 1])[:, None])),
            ]
        )
        for mod in [1.0, (1.0 - pol), conductive]:
            f = w * mod
            directional = np.einsum("ij,ijk,ijl->ikl", f, u, u)
            eig = np.linalg.eigvalsh(directional)
            x.extend([eig[:, 0], eig[:, 2], eig[:, 0] / np.maximum(eig[:, 2], 1.0e-8)])
    n = np.array([len(s[0]) for s in env])
    site = np.repeat(np.arange(len(n)), n)
    feat = np.column_stack(x).astype("f4")
    return aggregate(feat, site, n)


def features(materials, table):
    x, n, a = chemical(materials)
    c = cell(materials, n, a)
    i = ionic_values(a, table)
    print("Built chemical features", len(x), flush=True)
    b = np.vstack(
        [contacts(materials[k : k + 650], table) for k in range(0, len(materials), 650)]
    )
    print("Built local geometry features", len(b), flush=True)
    s = np.vstack([symmetry(item) for item in materials])
    blocks = dict(x=x, c=c, i=i, b=b, s=s)
    if not all(np.isfinite(v).all() for v in blocks.values()):
        raise ValueError("Nonfinite input features")
    return blocks
