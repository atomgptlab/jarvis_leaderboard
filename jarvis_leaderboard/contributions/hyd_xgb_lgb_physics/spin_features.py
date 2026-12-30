"""Structure-only electron-count and ligand-field proxies for JARVIS atoms.

The nominal charge budget is a heuristic, not a fitted oxidation-state solver.
Only the parity features marked "cell" depend on the chosen cell multiplicity.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import gcd

import numpy as np
from pymatgen.core import Element
from pymatgen.optimization.neighbors import find_points_in_spheres


def _series(start, names):
    return {sym: i for i, sym in enumerate(names.split(), start)}


_D3 = _series(3, "Sc Ti V Cr Mn Fe Co Ni Cu")
_D = {**_D3, **_series(3, "Y Zr Nb Mo Tc Ru Rh Pd Ag"),
      **_series(4, "Hf Ta W Re Os Ir Pt Au")}
_F = {**_series(0, "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu"),
      **_series(0, "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr")}
_DONOR = {s: charge for charge, syms in [
    (1, "Li Na K Rb Cs Fr"), (2, "Be Mg Ca Sr Ba Ra Zn Cd Hg"),
    (3, "B Al Ga In Tl"), (4, "Si Ge Sn Pb")] for s in syms.split()}
_LIGAND = {s: charge for charge, syms in [
    (1, "F Cl Br I H"), (2, "O S Se Te"), (3, "N P As Sb Bi"),
    (4, "C")] for s in syms.split()}
_OXO = {s: charge for charge, syms in [
    (1, "H"), (4, "C"), (5, "N P As Sb Bi"), (6, "S Se Te")]
    for s in syms.split()}

_COUNTS = (
    "odd_cell", "odd_reduced_formula", "odd_d_sites_cell", "odd_f_sites_cell",
    "odd_non_f_cell", "d3_site_fraction_of_d", "d_group_mean", "d_group_std",
    "d_charge_budget", "d_charge_deficit", "d_charge_excess",
    "d_electrons_mean", "d_high_per_atom", "d_high_max", "d_low_per_atom",
    "d_spin_ambiguity", "d3_high_per_atom", "d3_low_per_atom",
    "d3_open_fraction", "d3_half_filled_proximity", "f3_high_per_atom",
    "f3_high_max", "ionic_spin_density", "ionic_spin_imbalance_per_atom",
)
_LOCAL = (
    "ligand_count", "bond_dispersion", "polar_asymmetry", "axial_anisotropy",
    "ligand_r5", "metal_r5", "same_metal_fraction", "ligand_weighted_spin",
)


def feature_names():
    return (["spin_" + key for key in _COUNTS]
            + [f"spin_local_{key}_{stat}" for key in _LOCAL for stat in ("mean", "max")])


@lru_cache(maxsize=None)
def _z(symbol):
    return Element(symbol).Z


def _mean(x):
    return float(x.mean()) if x.size else 0.0


def _local(lattice, xyz, d, ligand, z, high):
    # First shell around d sites. Periodic images of the center are kept.
    sites = np.flatnonzero(d)
    if not sites.size:
        return [0.0] * (2 * len(_LOCAL))
    i, j, offsets, r = find_points_in_spheres(
        xyz, xyz[sites], 4.5, np.ones(3, dtype=np.int64), lattice, tol=1e-8)
    n = len(sites)
    valid = r > 1e-6
    near = np.full(n, 4.5)
    np.minimum.at(near, i[valid], r[valid])
    keep = valid & (r <= near[i] * 1.28 + 1e-8)
    i, j, r = i[keep], j[keep], r[keep]
    u = (xyz[j] + offsets[keep] @ lattice - xyz[sites[i]]) / r[:, None]

    def total(weights):
        return np.bincount(i, weights=weights, minlength=n).astype(float)

    cn = np.maximum(1, np.bincount(i, minlength=n))
    r_mean = total(r) / cn
    spread = np.sqrt(total(np.square(r - r_mean[i])) / cn) / np.maximum(r_mean, 1e-8)
    polarity = np.sqrt(sum(total(t) ** 2 for t in u.T)) / cn
    # Traceless angular second moment. Isotropic shells give 0, collinear 1.
    tensor = sum((1 if a == b else 2) * total(u[:, a] * u[:, b]) ** 2
                 for a in range(3) for b in range(a, 3))
    anisotropy = np.sqrt(np.maximum(0, 1.5 * tensor / cn**2 - 0.5))
    fifth = (2.0 / np.maximum(r, 0.8)) ** 5
    lig = total(ligand[j] * fifth)
    features = (total(ligand[j]), spread, polarity, anisotropy,
                lig, total(d[j] * fifth), total(z[j] == z[sites[i]]) / cn,
                high[sites] / (1.0 + lig))
    return [float(v) for col in features for v in (col.mean(), col.max())]


def featurize_atoms(atoms, jid=None):
    """Return 40 float32 columns without label, split or fitted state."""
    symbols = atoms["elements"]
    n = len(symbols)
    lattice = np.ascontiguousarray(atoms["lattice_mat"], dtype=np.float64)
    coords = np.asarray(atoms["coords"], dtype=np.float64)
    xyz = np.ascontiguousarray(coords if atoms["cartesian"] else coords @ lattice)
    z = np.array([_z(s) for s in symbols])
    group = np.array([_D.get(s, 0) for s in symbols])
    d = group > 0
    d3 = np.array([s in _D3 for s in symbols])
    f = np.array([s in _F for s in symbols])
    f_count = np.array([_F.get(s, 0) for s in symbols])
    f_spin = np.minimum(f_count, 14 - f_count)
    oxo = "O" in symbols or "F" in symbols
    # In oxyanions, the central atom can be a donor (P in PO4, S in SO4).
    accept = np.array([_LIGAND.get(s, 0) if not (oxo and s in _OXO) else 0
                       for s in symbols])
    donor = sum(_DONOR.get(s, 0) + (_OXO.get(s, 0) if oxo else 0)
                for s in symbols) + 3 * f.sum()
    nd = int(d.sum())
    budget = float(accept.sum() - donor) / nd if nd and accept.any() else 0.0
    filling = np.clip(group - max(budget, 0.0), 0.0, 10.0)
    high = np.minimum(filling, 10 - filling)
    # Piecewise-linear interpolation of octahedral low-spin unpaired counts.
    low = np.interp(filling, [0, 3, 6, 8, 10], [0, 3, 0, 2, 0])
    spin = high + f_spin
    formula_units = gcd(*Counter(symbols).values())
    total_z = int(z.sum())
    values = [
        total_z % 2, (total_z // formula_units) % 2, nd % 2, int(f.sum()) % 2,
        int(z[~f].sum()) % 2, d3.sum() / max(1, nd), _mean(group[d]),
        group[d].std() if nd else 0.0, budget, max(0, -budget),
        np.maximum(budget - group[d], 0).sum() / max(1, nd), _mean(filling[d]),
        high.mean(), high.max(), low.mean(), (high - low).mean(),
        high[d3].sum() / n, low[d3].sum() / n, (d3 & (high > 0)).mean(),
        np.maximum(0.0, high[d3] - 3.0).sum() / n, f_spin.mean(), f_spin.max(),
        spin.sum() / abs(np.linalg.det(lattice)),
        max(0.0, 2 * spin.max() - spin.sum() / formula_units) * formula_units / n,
    ]
    values.extend(_local(lattice, xyz, d, accept > 0, z, high))
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (len(feature_names()),) or not np.isfinite(result).all():
        raise ValueError(f"Invalid spin feature row for {jid}")
    return result


def compute_one(item):
    jid, atoms = item
    return jid, featurize_atoms(atoms, jid)
