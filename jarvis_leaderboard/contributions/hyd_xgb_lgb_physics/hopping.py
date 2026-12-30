"""Dimensionless, structure-only proxies for orbital overlap and ligand bridges."""
from __future__ import annotations

from functools import lru_cache
import warnings

import numpy as np
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
from pymatgen.core import Element
from pymatgen.optimization.neighbors import find_points_in_spheres


_D3 = "Sc Ti V Cr Mn Fe Co Ni Cu".split()
_D = {s: g for row in (_D3, "Y Zr Nb Mo Tc Ru Rh Pd Ag".split(),
                       "Hf Ta W Re Os Ir Pt Au".split())
      for g, s in enumerate(row, 12 - len(row))}
_F = {s: n for row in ("Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb",
                       "Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No")
      for n, s in enumerate(row.split(), 1)}
_LIGAND = frozenset("B C N O F Si P S Cl Ge As Se Br Sn Sb Te I Pb Bi".split())
_KEYS = ("direct_width", "ligand_width", "other_width", "effective_coord",
         "transfer", "occupation", "open_narrow", "open_narrow_3d",
         "open_narrow_f", "direct_open_pair", "direct_fill_mismatch",
         "bridge_opposed", "bridge_orthogonal", "bridge_balance")


def feature_names():
    return [f"hop_{key}_{stat}" for key in _KEYS for stat in ("mean", "max")]


@lru_cache(maxsize=None)
def _element(s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        chi = float(Element(s).X or 0.0)
    radius = float(CovalentRadius.radius.get(s, 1.5))
    # Keep fixed neutral covalent radii and Pauling electronegativities only.
    return (radius if 0 < radius < 4 else 1.5, chi if np.isfinite(chi) else 0.0,
            s in _D3, s in _F, s in _LIGAND, _F.get(s, _D.get(s, 0)))


def _bridges(ligands, direction, weights, n):
    """Evaluate all ligand-centered angles via first/second Cartesian moments.

    For edges i and j ending on the same ligand, the two angular kernels are
    ((1 - cos(theta))/2)^2 and 1 - cos(theta)^2. Both vanish for the self edge.
    """
    if not len(ligands):
        return np.zeros(0), np.zeros(0)
    moments = np.zeros((n, 3, 3))
    vector = np.zeros((n, 3))
    weighted = direction * weights[:, None]
    np.add.at(vector, ligands, weighted)
    np.add.at(moments, ligands, weighted[:, :, None] * direction[:, None, :])
    total = np.bincount(ligands, weights=weights, minlength=n)[ligands]
    linear = np.einsum("ij,ij->i", direction, vector[ligands])
    square = np.einsum("ij,ijk,ik->i", direction, moments[ligands], direction)
    opposed = 0.25 * (total - 2 * linear + square)
    orthogonal = total - square
    return np.where(opposed > 1e-10, opposed, 0.0), np.where(orthogonal > 1e-10, orthogonal, 0.0)


def featurize_atoms(atoms, jid=None):
    """Return 28 float32 columns with no inputs beyond the given structure."""
    symbols = atoms["elements"]
    n = len(symbols)
    if not any(s in _D or s in _F for s in symbols):
        return np.zeros(len(feature_names()), dtype=np.float32)
    radius, chi, first, f, ligand, count = np.array([_element(s) for s in symbols]).T
    metal = count > 0
    sites = np.flatnonzero(metal)
    lattice = np.ascontiguousarray(atoms["lattice_mat"], dtype=float)
    coords = np.asarray(atoms["coords"], dtype=float)
    xyz = np.ascontiguousarray(coords if atoms["cartesian"] else coords @ lattice)
    i, j, offset, r = find_points_in_spheres(
        xyz, xyz[sites], 5.5, np.ones(3, dtype=np.int64), lattice, tol=1e-8)
    keep = (r > 1e-6) & (r < 5.5)
    i, j, r = sites[i[keep]], j[keep], r[keep]
    is_ligand = ligand[j] > 0
    is_metal = metal[j]
    other = ~(is_ligand | is_metal)

    def total(values):
        return np.bincount(i, weights=values, minlength=n).astype(float)

    # Squared amplitudes for dd, df, ff, dp and fp pairs, with a smooth cutoff.
    relative = np.minimum((radius[i] + radius[j]) / r, 1.7)
    exponent = np.where(is_metal, 10 + 2 * (f[i] + f[j]), 7 + 2 * f[i])
    taper = np.clip(5.5 - r, 0, 1)
    diff = np.where((chi[i] > 0) & (chi[j] > 0), chi[j] - chi[i], 0.0)
    overlap = relative**exponent * (taper**2 * (3 - 2 * taper))
    weight = overlap / (1 + diff**2)
    direct = total(weight * is_metal)
    ligand_width = total(weight * is_ligand)
    rest = total(weight * other)
    strength = direct + ligand_width + rest
    coordination = strength**2 / np.maximum(total(weight**2), 1e-9)
    # Continuous charge-transfer proxy from the local electronegativity contrast.
    transfer = total(overlap * np.tanh(diff)) / np.maximum(total(overlap), 1e-9)
    capacity = 10 + 4 * f
    filling = np.clip((count - 3 * transfer * (1 - f)) / capacity, 0, 1)
    openness = 4 * filling * (1 - filling)
    narrow = openness / np.sqrt(1 + strength)
    pair = total(weight * is_metal * openness[j]) * openness
    mismatch = total(weight * is_metal * np.abs(filling[i] - filling[j]))
    mismatch /= np.maximum(direct, 1e-9)

    # Recenter the selected periodic images on their shared ligand.
    direction = (xyz[j[is_ligand]] + offset[keep][is_ligand] @ lattice
                 - xyz[i[is_ligand]]) / r[is_ligand, None]
    bridge_weight = weight[is_ligand] * openness[i[is_ligand]]
    opposed, orthogonal = _bridges(j[is_ligand], direction, bridge_weight, n)

    def aggregate(values):
        return np.bincount(i[is_ligand], weights=bridge_weight * values, minlength=n)

    straight, right = aggregate(opposed), aggregate(orthogonal)
    columns = (np.sqrt(direct), np.sqrt(ligand_width), np.sqrt(rest), coordination,
               transfer, filling, narrow, narrow * first, narrow * f, pair, mismatch,
               straight, right, (straight - right) / (1 + straight + right))
    features = np.asarray([(col[sites].mean(), col[sites].max())
                           for col in columns], dtype=np.float32).ravel()
    if features.shape != (len(feature_names()),) or not np.isfinite(features).all():
        raise ValueError(f"Invalid hopping feature row for {jid}")
    return features


def compute_one(item):
    jid, atoms = item
    return jid, featurize_atoms(atoms, jid)
