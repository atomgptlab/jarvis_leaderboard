"""Analytical thermochemical & Born-Haber compositional descriptors for SimPhys.

Designed for experimental formation-energy and thermochemical property prediction
strictly from nominal chemical formulas—requiring no crystal structures, no
candidate-material DFT runs, and no material-level DFT database lookups.

Three modular physical blocks (38 descriptors total, zero NaNs):
- Block T1 (16 dims): Oxidation-state assignment, cumulative/marginal higher-order
  NIST ionization energies (sum_{k=1}^{z+} I_k, I_{z+}, I_2, I_3), anion electron
  affinity gain, post-oxidation d-shell stability (d^0/d^5/d^10), and 6s^2 inert-pair
  heavy-cation fraction.
- Block T2 (16 dims): Standard elemental atomization enthalpies (NIST-JANAF / CRC
  in eV/atom, accurately capturing strong diatomic references such as N2/O2/H2/C vs
  weak F2), Kapustinskii electrostatic lattice-energy proxy, Born-Haber cycle energy
  balance proxy, Fajans polarizing power (z+/r+^2), atomic dipole polarizability,
  covalent radius mismatch, Pauling pair-enthalpy proxy, and elemental reference flag.
- Block T3 (6 dims): Dual-track Miedema binary liquid mixing enthalpy (reusing the
  75-element, 2,628-pair Takeuchi-Inoue 2005 table) with coverage-aware hybrid
  combination for intermetallics and metalloid alloys.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

from simphys.domains._miedema_ti2005 import MIEDEMA_TI2005
from simphys.domains.electronic import (
    ELECTRONIC_FEATURE_NAMES,
    InorganicElectronicFeaturizer,
)

warnings.filterwarnings("ignore", category=UserWarning)

_KJ_MOL_TO_EV = 1.0 / 96.48533212

# =============================================================================
# 1. Standard Elemental Atomization Enthalpies Delta H_atom^0 at 298 K (kJ/mol)
#    Source: NIST-JANAF Thermochemical Tables & CRC Handbook of Chemistry and Physics.
#    Accurately reflects bond dissociation for molecular reference states (N2, O2,
#    H2, F2, Cl2, Br2, I2, C-graphite, P4, S8) and sublimation enthalpies for solids.
# =============================================================================
_ATOMIZATION_KJ_MOL: Dict[str, float] = {
    "H": 218.0, "He": 0.0,
    "Li": 159.3, "Be": 324.0, "B": 565.0, "C": 716.7, "N": 472.7, "O": 249.2, "F": 79.4, "Ne": 0.0,
    "Na": 107.5, "Mg": 147.1, "Al": 330.0, "Si": 450.0, "P": 316.5, "S": 277.2, "Cl": 121.3, "Ar": 0.0,
    "K": 89.0, "Ca": 177.8, "Sc": 377.8, "Ti": 473.0, "V": 514.2, "Cr": 396.6, "Mn": 280.7,
    "Fe": 416.3, "Co": 424.7, "Ni": 429.7, "Cu": 337.4, "Zn": 130.4, "Ga": 277.0, "Ge": 372.0,
    "As": 302.5, "Se": 227.1, "Br": 111.9, "Kr": 0.0,
    "Rb": 80.9, "Sr": 164.4, "Y": 421.3, "Zr": 608.8, "Nb": 725.9, "Mo": 658.1, "Tc": 678.0,
    "Ru": 642.7, "Rh": 556.9, "Pd": 378.2, "Ag": 284.9, "Cd": 111.8, "In": 243.3, "Sn": 301.2,
    "Sb": 262.3, "Te": 196.7, "I": 106.8, "Xe": 0.0,
    "Cs": 76.5, "Ba": 180.0, "La": 431.0, "Ce": 422.6, "Pr": 355.6, "Nd": 327.6, "Pm": 348.0,
    "Sm": 206.7, "Eu": 175.3, "Gd": 397.5, "Tb": 388.7, "Dy": 290.4, "Ho": 300.8, "Er": 317.1,
    "Tm": 232.2, "Yb": 152.1, "Lu": 427.6, "Hf": 619.2, "Ta": 782.0, "W": 849.4, "Re": 769.9,
    "Os": 791.0, "Ir": 665.3, "Pt": 565.3, "Au": 368.2, "Hg": 61.4, "Tl": 182.2, "Pb": 195.2,
    "Bi": 207.1, "Po": 144.0, "At": 92.0, "Rn": 0.0,
    "Fr": 73.0, "Ra": 159.0, "Ac": 406.0, "Th": 602.0, "Pa": 660.0, "U": 533.0, "Np": 465.0,
    "Pu": 345.0, "Am": 284.0, "Cm": 387.0, "Bk": 310.0, "Cf": 196.0, "Es": 133.0, "Fm": 140.0,
}

# =============================================================================
# 2. Ground-State Static Electric Dipole Polarizability (Angstrom^3)
#    Source: Schwerdtfeger & Nagle (2019), Molecular Physics (converted from a.u. * 0.1481847).
# =============================================================================
_POLARIZABILITY_ANG3: Dict[str, float] = {
    "H": 0.667, "He": 0.205,
    "Li": 24.33, "Be": 5.60, "B": 3.03, "C": 1.67, "N": 1.10, "O": 0.802, "F": 0.557, "Ne": 0.396,
    "Na": 24.11, "Mg": 10.60, "Al": 8.34, "Si": 5.53, "P": 3.63, "S": 2.90, "Cl": 2.18, "Ar": 1.641,
    "K": 43.06, "Ca": 22.80, "Sc": 17.80, "Ti": 14.60, "V": 12.40, "Cr": 11.60, "Mn": 9.40,
    "Fe": 8.40, "Co": 7.50, "Ni": 6.80, "Cu": 6.70, "Zn": 5.75, "Ga": 8.12, "Ge": 6.07,
    "As": 4.31, "Se": 3.77, "Br": 3.05, "Kr": 2.484,
    "Rb": 47.39, "Sr": 27.60, "Y": 22.70, "Zr": 17.90, "Nb": 15.70, "Mo": 12.80, "Tc": 11.40,
    "Ru": 9.60, "Rh": 8.60, "Pd": 4.80, "Ag": 7.20, "Cd": 7.36, "In": 10.20, "Sn": 7.70,
    "Sb": 6.60, "Te": 5.50, "I": 4.70, "Xe": 4.044,
    "Cs": 59.42, "Ba": 39.70, "La": 31.10, "Ce": 29.60, "Pr": 28.20, "Nd": 31.40, "Pm": 30.10,
    "Sm": 28.80, "Eu": 27.70, "Gd": 23.50, "Tb": 25.50, "Dy": 24.50, "Ho": 23.60, "Er": 22.70,
    "Tm": 21.80, "Yb": 21.00, "Lu": 21.90, "Hf": 16.20, "Ta": 13.10, "W": 11.10, "Re": 9.70,
    "Os": 8.50, "Ir": 7.60, "Pt": 6.50, "Au": 5.80, "Hg": 5.02, "Tl": 7.60, "Pb": 6.80,
    "Bi": 7.40, "Po": 6.80, "At": 6.00, "Rn": 5.30,
    "Fr": 47.10, "Ra": 38.30, "Ac": 32.10, "Th": 32.10, "Pa": 25.40, "U": 24.90, "Np": 24.80,
    "Pu": 24.50, "Am": 23.30, "Cm": 23.00, "Bk": 22.70, "Cf": 20.50, "Es": 19.70, "Fm": 23.80,
}

# =============================================================================
# 3. Single-Bond Covalent Radii (Angstrom) — Pyykko (2009) / Cordero et al. (2008)
# =============================================================================
_COVALENT_RADIUS_ANG: Dict[str, float] = {
    "H": 0.31, "He": 0.28,
    "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39,
    "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20,
    "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47,
    "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39,
    "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Pm": 1.99,
    "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89,
    "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51,
    "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46,
    "Bi": 1.48, "Po": 1.40, "At": 1.50, "Rn": 1.50,
    "Fr": 2.60, "Ra": 2.21, "Ac": 2.15, "Th": 2.06, "Pa": 2.00, "U": 1.96, "Np": 1.90,
    "Pu": 1.87, "Am": 1.80, "Cm": 1.69, "Bk": 1.66, "Cf": 1.68, "Es": 1.65, "Fm": 1.67,
}

# Heavy post-transition / noble metals showing strong relativistic 6s^2 / 5d^10 inert-pair effects
_INERT_PAIR_HEAVY = {"Ag", "Cd", "In", "Sn", "Sb", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po"}
_NONMETALS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "Te", "I", "At", "He", "Ne", "Ar", "Kr", "Xe", "Rn"}
_HALOGENS = {"F", "Cl", "Br", "I", "At"}
_CHALCOGENS = {"O", "S", "Se", "Te"}

T1_FEATURE_NAMES: List[str] = [
    "th_ox_balanced",
    "th_ox_imbalance",
    "th_q_transfer_per_atom",
    "th_cat_z_mean",
    "th_cat_z_max",
    "th_an_z_abs_mean",
    "th_ie_cum_per_atom",
    "th_ie_per_electron",
    "th_ie_marginal_max",
    "th_ie_marginal_wmean",
    "th_ie_second_wmean",
    "th_ie_third_wmean",
    "th_ea_gain_per_atom",
    "th_cat_d_rem_mean",
    "th_cat_d_closed_shell_frac",
    "th_cat_inert_pair_frac",
]

T2_FEATURE_NAMES: List[str] = [
    "th_atomization_eV_wmean",
    "th_atomization_eV_std",
    "th_atomization_eV_max",
    "th_atomization_eV_min",
    "th_kapustinskii_u_per_atom",
    "th_born_haber_balance_eV",
    "th_ionic_rad_sum_inv",
    "th_ionic_rad_ratio",
    "th_cat_polarizing_power",
    "th_polarizability_wmean",
    "th_polarizability_an_mean",
    "th_polarizability_cat_mean",
    "th_covalent_rad_wmean",
    "th_covalent_rad_mismatch",
    "th_pauling_enthalpy_proxy_eV",
    "th_is_elemental",
]

T3_FEATURE_NAMES: List[str] = [
    "th_miedema_dh_eV",
    "th_miedema_dh_min_pair_eV",
    "th_miedema_dh_max_pair_eV",
    "th_miedema_pair_coverage",
    "th_hybrid_enthalpy_proxy_eV",
    "th_nonmetal_frac",
]

THERMO_DELTA_FEATURE_NAMES: List[str] = T1_FEATURE_NAMES + T2_FEATURE_NAMES + T3_FEATURE_NAMES


@lru_cache(maxsize=128)
def _elem_thermo_props(symbol: str) -> Dict[str, object]:
    """Cached pure-element experimental thermochemical & atomic constants (zero NaNs)."""
    e = Element(symbol)
    eneg = float(e.X) if (e.X is not None and math.isfinite(float(e.X))) else 1.30
    ies = [float(v) for v in (e.ionization_energies or []) if v is not None and math.isfinite(float(v))]
    if not ies:
        ies = [6.5, 13.0, 22.0, 35.0]
    ea = float(e.electron_affinity) if (e.electron_affinity is not None and math.isfinite(float(e.electron_affinity))) else 0.0

    # Preferred oxidation state ordering (ICSD priority, fallback to common/all)
    icsd_ox = [int(x) for x in (e.icsd_oxidation_states or []) if int(x) != 0]
    comm_ox = [int(x) for x in (e.common_oxidation_states or []) if int(x) != 0]
    all_ox = [int(x) for x in (e.oxidation_states or []) if int(x) != 0]
    pref_ox: List[int] = []
    for src in (comm_ox, icsd_ox, all_ox):
        for v in src:
            if v not in pref_ox:
                pref_ox.append(v)
    if not pref_ox:
        pref_ox = [3] if e.Z >= 57 else [1]

    # Ionic radii dictionary {ox: radius_ang}
    ir_map: Dict[int, float] = {}
    if e.ionic_radii:
        for k, v in e.ionic_radii.items():
            try:
                if v is not None and math.isfinite(float(v)) and float(v) > 0:
                    ir_map[int(k)] = float(v)
            except Exception:
                pass

    cov_r = _COVALENT_RADIUS_ANG.get(symbol, 1.40)
    atom_ev = _ATOMIZATION_KJ_MOL.get(symbol, 300.0) * _KJ_MOL_TO_EV
    pol = _POLARIZABILITY_ANG3.get(symbol, 12.0)

    # Neutral valence (row)s and (row-1)d electron counts for post-oxidation d-shell estimation
    is_tm = bool(e.is_transition_metal or e.group in (11, 12))
    n_s_outer = 0
    n_d_neutral = 0
    try:
        fes = e.full_electronic_structure
        row = int(e.row)
        if fes:
            n_s_outer = sum(int(cnt) for n, orb, cnt in fes if n == row and orb == "s")
            n_d_neutral = sum(int(cnt) for n, orb, cnt in fes if n == row - 1 and orb == "d")
    except Exception:
        pass

    return {
        "Z": int(e.Z),
        "eneg": eneg,
        "ies": tuple(ies),
        "ea": ea,
        "pref_ox": tuple(pref_ox),
        "comm_ox": tuple(comm_ox if comm_ox else pref_ox[:2]),
        "ir_map": ir_map,
        "cov_r": cov_r,
        "atom_ev": atom_ev,
        "pol": pol,
        "n_d_neutral": int(n_d_neutral),
        "n_s_outer": int(n_s_outer),
        "is_tm": is_tm,
    }


def _cumulative_ie(ies: Tuple[float, ...], z: float) -> Tuple[float, float]:
    """Compute cumulative ionization energy sum_{k=1}^{z} I_k and marginal I_z (supports continuous z >= 0)."""
    if z <= 0.0:
        return 0.0, 0.0
    z_clamped = min(float(z), float(len(ies)))
    whole = int(math.floor(z_clamped))
    rem = z_clamped - whole
    cum = float(sum(ies[:whole]))
    if rem > 1e-9 and whole < len(ies):
        cum += rem * float(ies[whole])
    marg_idx = min(max(int(math.ceil(z_clamped)) - 1, 0), len(ies) - 1)
    return cum, float(ies[marg_idx])


def _ionic_radius_for_ox(props: Dict[str, object], z: float) -> float:
    """Estimate Shannon-like ionic radius (Angstrom) for oxidation state z."""
    ir_map: Dict[int, float] = props["ir_map"]  # type: ignore[assignment]
    cov_r = float(props["cov_r"])
    if z == 0.0:
        return cov_r
    z_int = int(round(z))
    if z_int in ir_map:
        return ir_map[z_int]
    # Filter same-sign radii and interpolate / pick nearest
    same_sign = sorted((k, v) for k, v in ir_map.items() if (k > 0) == (z > 0))
    if same_sign:
        best_k, best_v = min(same_sign, key=lambda kv: abs(kv[0] - z))
        # Mild charge-contraction adjustment (~0.06 Angstrom per unit charge step)
        adj = best_v - 0.06 * (abs(z) - abs(best_k)) if z > 0 else best_v + 0.06 * (abs(z) - abs(best_k))
        return float(max(0.25, min(2.60, adj)))
    # Physical fallback for H+, H-, Es, Fm, or unlisted oxidation states
    if props["Z"] == 1:
        return 0.30 if z > 0 else 1.40
    if z > 0:
        return float(max(0.35, cov_r * (0.85 - 0.07 * min(z, 6.0))))
    return float(min(2.30, cov_r + 0.65))


def _assign_oxidation_states(
    els: List[str],
    fracs: np.ndarray,
    props_list: List[Dict[str, object]],
) -> Tuple[np.ndarray, float, float]:
    """Assign physically plausible oxidation states {z_i} respecting electronegativity & charge neutrality.

    Returns:
        zs: array of effective oxidation states per element
        balanced: 1.0 if exact integer charge neutrality found else 0.0
        imbalance: |sum(c_i * z_i)| residual net charge per atom
    """
    n = len(els)
    if n == 1:
        return np.zeros(1, dtype=float), 1.0, 0.0

    enegs = np.array([float(p["eneg"]) for p in props_list], dtype=float)
    # Pure intermetallics (no nonmetals and tiny eneg spread): near-zero formal charge transfer
    if all(e not in _NONMETALS for e in els) and float(enegs.max() - enegs.min()) < 0.70:
        return np.zeros(n, dtype=float), 0.0, 0.0

    # Candidate states per element ordered by chemical plausibility
    order = np.argsort(enegs)  # least electronegative -> most electronegative
    max_eneg = float(enegs.max())

    cand_lists: List[List[Tuple[int, float]]] = []
    for i, (sym, p) in enumerate(zip(els, props_list)):
        pref: Tuple[int, ...] = p["pref_ox"]  # type: ignore[assignment]
        comm: Tuple[int, ...] = p["comm_ox"]  # type: ignore[assignment]
        en = float(p["eneg"])
        cands: List[Tuple[int, float]] = []
        # Strongly electronegative elements (or most electronegative nonmetal) take negative states first
        is_most_eneg = (en >= max_eneg - 1e-6) and (sym in _NONMETALS)
        for rank, val in enumerate(pref):
            pen = 0.08 * rank + (0.0 if val in comm else 0.35)
            # Penalize wrong polarity relative to electronegativity ranking
            if is_most_eneg and val > 0:
                pen += 2.5
            elif (sym not in _NONMETALS) and val < 0:
                pen += 3.0
            elif (en == float(enegs.min())) and val < 0:
                pen += 2.5
            cands.append((val, pen))
        # Deduplicate keeping lowest penalty and cap at 5 candidates per element for speed
        best_map: Dict[int, float] = {}
        for v, pen in cands:
            if v not in best_map or pen < best_map[v]:
                best_map[v] = pen
        sorted_cands = sorted(best_map.items(), key=lambda kv: kv[1])[:5]
        cand_lists.append(sorted_cands)

    # Exact combinatorial search for n <= 5 (covers 100% of SSUB and nearly all inorganic formulas)
    best_zs = np.zeros(n, dtype=float)
    best_obj = 1e9
    best_imb = 1e9
    best_bal = 0.0

    if n <= 5:
        cur = [0] * n

        def dfs(idx: int, net_q: float, pen_sum: float) -> None:
            nonlocal best_obj, best_imb, best_bal, best_zs
            if idx == n:
                imb = abs(net_q)
                # Verify electronegativity sign consistency: higher-eneg negative, lower-eneg positive
                sign_pen = 0.0
                for a in range(n):
                    for b in range(a + 1, n):
                        if enegs[a] < enegs[b] - 0.15 and cur[a] < 0 and cur[b] > 0:
                            sign_pen += 2.0
                        elif enegs[b] < enegs[a] - 0.15 and cur[b] < 0 and cur[a] > 0:
                            sign_pen += 2.0
                obj = 12.0 * imb + pen_sum + sign_pen
                if obj < best_obj:
                    best_obj = obj
                    best_imb = imb
                    best_bal = 1.0 if imb < 1e-4 else 0.0
                    best_zs = np.array(cur, dtype=float)
                return

            fi = float(fracs[idx])
            for val, pen in cand_lists[idx]:
                cur[idx] = val
                dfs(idx + 1, net_q + fi * val, pen_sum + fi * pen)

        dfs(0, 0.0, 0.0)
    else:
        # Greedy assignment for >5 elements
        for i in range(n):
            best_zs[i] = float(cand_lists[i][0][0])
        best_imb = float(abs(np.dot(fracs, best_zs)))
        best_bal = 1.0 if best_imb < 1e-4 else 0.0

    # If unbalanced (e.g., suboxides, non-stoichiometric carbides/nitrides, alloys with nonmetals),
    # compute charge-scaled continuous effective oxidation state while preserving imbalance info
    if best_bal < 0.5:
        pos_q = float(sum(fracs[i] * best_zs[i] for i in range(n) if best_zs[i] > 0))
        neg_q = float(sum(fracs[i] * (-best_zs[i]) for i in range(n) if best_zs[i] < 0))
        if pos_q > 1e-8 and neg_q > 1e-8:
            # Scale the excess side toward neutrality so effective transfer reflects limiting reactant
            if pos_q > neg_q:
                scale = neg_q / pos_q
                best_zs = np.where(best_zs > 0, best_zs * scale, best_zs)
            else:
                scale = pos_q / neg_q
                best_zs = np.where(best_zs < 0, best_zs * scale, best_zs)
        elif neg_q <= 1e-8:
            # All positive (e.g., intermetallic with slight eneg difference): zero formal ionic charge
            best_zs = np.zeros(n, dtype=float)

    return best_zs, float(best_bal), float(best_imb)


def compute_thermo_delta_descriptors(
    comp: Optional[Composition],
    *,
    include_t1: bool = True,
    include_t2: bool = True,
    include_t3: bool = True,
) -> np.ndarray:
    """Compute modular T1 (16) + T2 (16) + T3 (6) thermochemical descriptors (zero NaNs)."""
    expected_dim = (16 if include_t1 else 0) + (16 if include_t2 else 0) + (6 if include_t3 else 0)
    if comp is None or len(comp.elements) == 0:
        return np.zeros(expected_dim, dtype=float)

    frac_comp = comp.fractional_composition
    at_dict = {str(el): float(amt) for el, amt in frac_comp.get_el_amt_dict().items() if float(amt) > 0}
    total = sum(at_dict.values())
    if total <= 0:
        return np.zeros(expected_dim, dtype=float)

    els = list(at_dict.keys())
    fracs = np.array([at_dict[e] / total for e in els], dtype=float)
    props_list = [_elem_thermo_props(e) for e in els]

    zs, ox_balanced, ox_imbalance = _assign_oxidation_states(els, fracs, props_list)

    # Cation / anion partitions
    cat_mask = zs > 1e-6
    an_mask = zs < -1e-6
    cat_w = float(np.sum(fracs[cat_mask]))
    an_w = float(np.sum(fracs[an_mask]))
    q_transfer = 0.5 * float(np.sum(fracs * np.abs(zs)))

    # ------------------------------------------------------------------
    # Block T1: Oxidation states, higher-order NIST IE & shell stability
    # ------------------------------------------------------------------
    ie_cum_per_atom = 0.0
    ie_marg_list: List[float] = []
    ie_marg_w: List[float] = []
    ea_gain_per_atom = 0.0
    d_rem_vals: List[float] = []
    d_rem_w: List[float] = []
    d_closed_w = 0.0
    inert_pair_w = 0.0

    for i, (sym, fi, zi, p) in enumerate(zip(els, fracs, zs, props_list)):
        ies: Tuple[float, ...] = p["ies"]  # type: ignore[assignment]
        if zi > 1e-6:
            cum_ie, marg_ie = _cumulative_ie(ies, zi)
            ie_cum_per_atom += fi * cum_ie
            ie_marg_list.append(marg_ie)
            ie_marg_w.append(fi)
            if sym in _INERT_PAIR_HEAVY:
                inert_pair_w += fi
            if p["is_tm"]:
                # Remaining d-electrons after removing outer s electrons first, then d electrons
                rem_after_s = max(0.0, zi - float(p["n_s_outer"]))
                d_rem = max(0.0, float(p["n_d_neutral"]) - rem_after_s)
                d_rem_vals.append(d_rem)
                d_rem_w.append(fi)
                # Closed / half-filled d-shell stability (d^0, d^5, d^10)
                if min(abs(d_rem - 0.0), abs(d_rem - 5.0), abs(d_rem - 10.0)) <= 0.35:
                    d_closed_w += fi
            else:
                # Main-group cation reaching noble-gas or d^10 closed shell
                d_closed_w += fi
        elif zi < -1e-6:
            ea_val = max(0.0, float(p["ea"]))
            # First electron affinity contributes positively; multi-valent anions (O2-, N3-)
            # have endothermic second/third EA, captured via linear EA scaling + anion charge
            ea_gain_per_atom += fi * ea_val * min(abs(zi), 1.5)

    cat_z_mean = float(np.sum(fracs[cat_mask] * zs[cat_mask]) / cat_w) if cat_w > 1e-9 else 0.0
    cat_z_max = float(np.max(zs[cat_mask])) if np.any(cat_mask) else 0.0
    an_z_abs_mean = float(np.sum(fracs[an_mask] * np.abs(zs[an_mask])) / an_w) if an_w > 1e-9 else 0.0
    ie_per_electron = ie_cum_per_atom / max(q_transfer, 1e-6) if q_transfer > 1e-6 else 0.0
    ie_marg_max = float(max(ie_marg_list)) if ie_marg_list else 0.0
    ie_marg_wmean = float(np.dot(ie_marg_w, ie_marg_list) / sum(ie_marg_w)) if ie_marg_w else 0.0

    ie2_arr = np.array([float(p["ies"][1]) if len(p["ies"]) > 1 else float(p["ies"][0]) * 2.0 for p in props_list], dtype=float)
    ie3_arr = np.array([float(p["ies"][2]) if len(p["ies"]) > 2 else float(p["ies"][-1]) * 1.8 for p in props_list], dtype=float)
    ie2_wmean = float(np.dot(fracs, ie2_arr))
    ie3_wmean = float(np.dot(fracs, ie3_arr))

    cat_d_rem_mean = float(np.dot(d_rem_w, d_rem_vals) / sum(d_rem_w)) if d_rem_w else 0.0
    cat_d_closed_frac = float(d_closed_w / cat_w) if cat_w > 1e-9 else 0.0
    cat_inert_pair_frac = float(inert_pair_w / cat_w) if cat_w > 1e-9 else 0.0

    t1 = [
        ox_balanced,
        ox_imbalance,
        q_transfer,
        cat_z_mean,
        cat_z_max,
        an_z_abs_mean,
        ie_cum_per_atom,
        ie_per_electron,
        ie_marg_max,
        ie_marg_wmean,
        ie2_wmean,
        ie3_wmean,
        ea_gain_per_atom,
        cat_d_rem_mean,
        cat_d_closed_frac,
        cat_inert_pair_frac,
    ]

    # ------------------------------------------------------------------
    # Block T2: Born-Haber, Kapustinskii lattice energy & polarizability
    # ------------------------------------------------------------------
    atom_arr = np.array([float(p["atom_ev"]) for p in props_list], dtype=float)
    atom_wmean = float(np.dot(fracs, atom_arr))
    atom_std = float(np.sqrt(max(0.0, float(np.dot(fracs, (atom_arr - atom_wmean) ** 2)))))
    atom_max = float(np.max(atom_arr))
    atom_min = float(np.min(atom_arr))

    # Effective cation and anion ionic radii for Kapustinskii lattice energy
    r_ions = np.array([_ionic_radius_for_ox(p, float(z)) for p, z in zip(props_list, zs)], dtype=float)
    if cat_w > 1e-9 and an_w > 1e-9:
        r_cat = float(np.sum(fracs[cat_mask] * r_ions[cat_mask]) / cat_w)
        r_an = float(np.sum(fracs[an_mask] * r_ions[an_mask]) / an_w)
        r_sum = max(r_cat + r_an, 0.8)
        r_sum_inv = 1.0 / r_sum
        r_ratio = r_cat / max(r_an, 0.3)
        # Kapustinskii lattice energy proxy per atom (eV/atom):
        # U_lat (kJ/mol per ion) = 1202.0 * (z+ * |z-| / (r+ + r-)) * (1 - 0.345 / (r+ + r-))
        # Scaled to per-atom eV using effective stoichiometric ion-pair density (q_transfer / max(z+,|z-|))
        kap_base_eV = (1202.0 * _KJ_MOL_TO_EV) * (cat_z_mean * an_z_abs_mean / r_sum) * max(0.2, 1.0 - 0.345 / r_sum)
        # Effective per-atom lattice energy (Kapustinskii factor * 0.5 since formula has ~2 ions per pair)
        kap_u_per_atom = kap_base_eV * min(1.0, q_transfer / max(0.5 * (cat_z_mean + an_z_abs_mean), 0.5))
        cat_pol_power = float(np.sum(fracs[cat_mask] * (zs[cat_mask] / np.maximum(r_ions[cat_mask] ** 2, 0.1))) / cat_w)
    else:
        r_sum_inv = 0.0
        r_ratio = 0.0
        kap_u_per_atom = 0.0
        cat_pol_power = 0.0

    # Net Born-Haber balance proxy (eV/atom): positive terms resist formation, lattice & EA favor formation
    born_haber_balance = atom_wmean + ie_cum_per_atom - ea_gain_per_atom - kap_u_per_atom

    pol_arr = np.array([float(p["pol"]) for p in props_list], dtype=float)
    pol_wmean = float(np.dot(fracs, pol_arr))
    pol_an_mean = float(np.sum(fracs[an_mask] * pol_arr[an_mask]) / an_w) if an_w > 1e-9 else pol_wmean
    pol_cat_mean = float(np.sum(fracs[cat_mask] * pol_arr[cat_mask]) / cat_w) if cat_w > 1e-9 else pol_wmean

    cov_arr = np.array([float(p["cov_r"]) for p in props_list], dtype=float)
    cov_wmean = float(np.dot(fracs, cov_arr))
    cov_mismatch = float(np.sqrt(max(0.0, float(np.dot(fracs, (1.0 - cov_arr / max(cov_wmean, 0.2)) ** 2)))))

    # Pairwise Pauling enthalpy proxy: -sum_{i<j} 4 c_i c_j (chi_i - chi_j)^2
    eneg_arr = np.array([float(p["eneg"]) for p in props_list], dtype=float)
    pauling_pair_eV = 0.0
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            pauling_pair_eV -= 4.0 * fracs[i] * fracs[j] * ((eneg_arr[i] - eneg_arr[j]) ** 2)

    is_elemental = 1.0 if len(els) == 1 else 0.0

    t2 = [
        atom_wmean,
        atom_std,
        atom_max,
        atom_min,
        kap_u_per_atom,
        born_haber_balance,
        r_sum_inv,
        r_ratio,
        cat_pol_power,
        pol_wmean,
        pol_an_mean,
        pol_cat_mean,
        cov_wmean,
        cov_mismatch,
        pauling_pair_eV,
        is_elemental,
    ]

    # ------------------------------------------------------------------
    # Block T3: Miedema binary mixing enthalpy dual-track complement
    # ------------------------------------------------------------------
    miedema_dh_kj = 0.0
    miedema_min_w_kj = 0.0
    miedema_max_w_kj = 0.0
    cov_w_sum = 0.0
    tot_w_sum = 0.0
    for i in range(len(els)):
        for j in range(i + 1, len(els)):
            wij = 4.0 * fracs[i] * fracs[j]
            tot_w_sum += wij
            hij = MIEDEMA_TI2005.get((els[i], els[j]))
            if hij is not None:
                cov_w_sum += wij
                miedema_dh_kj += wij * float(hij)
                sc_h = float(hij) * math.sqrt(fracs[i] * fracs[j])
                if sc_h < miedema_min_w_kj:
                    miedema_min_w_kj = sc_h
                if sc_h > miedema_max_w_kj:
                    miedema_max_w_kj = sc_h

    miedema_cov = float(cov_w_sum / tot_w_sum) if tot_w_sum > 1e-12 else 0.0
    miedema_dh_eV = miedema_dh_kj * _KJ_MOL_TO_EV
    miedema_min_eV = miedema_min_w_kj * _KJ_MOL_TO_EV
    miedema_max_eV = miedema_max_w_kj * _KJ_MOL_TO_EV
    # Coverage-blended formation enthalpy proxy combining metallic Miedema & ionic Pauling
    hybrid_enthalpy_eV = miedema_cov * miedema_dh_eV + (1.0 - miedema_cov) * (0.55 * pauling_pair_eV)
    nonmetal_frac = float(sum(fi for e, fi in zip(els, fracs) if e in _NONMETALS))

    t3 = [
        miedema_dh_eV,
        miedema_min_eV,
        miedema_max_eV,
        miedema_cov,
        hybrid_enthalpy_eV,
        nonmetal_frac,
    ]

    out: List[float] = []
    if include_t1:
        out.extend(t1)
    if include_t2:
        out.extend(t2)
    if include_t3:
        out.extend(t3)

    arr = np.asarray(out, dtype=float)
    return np.where(np.isfinite(arr), arr, 0.0)


class ThermodynamicsFeaturizer:
    """Modular thermochemical + electronic physics featurizer (sklearn fit/transform API).

    Combines SimPhys's 157-dim inorganic electronic descriptors with modular
    thermochemical blocks (T1: higher-order IE & oxidation-state shells,
    T2: Born-Haber / atomization / Kapustinskii / polarizability,
    T3: Takeuchi-Inoue 2005 Miedema mixing enthalpy complement).
    All zero-variance filters and optional elemental vocabularies are fitted
    strictly on the training split passed to `fit()`.
    """

    def __init__(
        self,
        *,
        include_electronic: bool = True,
        include_t1: bool = True,
        include_t2: bool = True,
        include_t3: bool = True,
        include_fractions: bool = False,
        include_wt: bool = False,
    ) -> None:
        self.include_electronic = bool(include_electronic)
        self.include_t1 = bool(include_t1)
        self.include_t2 = bool(include_t2)
        self.include_t3 = bool(include_t3)
        self.include_fractions = bool(include_fractions)
        self.include_wt = bool(include_wt)
        self._elec_feat: Optional[InorganicElectronicFeaturizer] = None
        self.selected_elec_cols_: List[str] = []
        self.selected_thermo_cols_: List[str] = []

    def _active_thermo_names(self) -> List[str]:
        names: List[str] = []
        if self.include_t1:
            names.extend(T1_FEATURE_NAMES)
        if self.include_t2:
            names.extend(T2_FEATURE_NAMES)
        if self.include_t3:
            names.extend(T3_FEATURE_NAMES)
        return names

    def _parse(self, formulas: Sequence[str]) -> List[Optional[Composition]]:
        out: List[Optional[Composition]] = []
        for f in formulas:
            try:
                out.append(Composition(str(f).strip()))
            except Exception:
                out.append(None)
        return out

    def fit(self, formulas: Sequence[str]) -> "ThermodynamicsFeaturizer":
        if self.include_electronic or self.include_fractions:
            self._elec_feat = InorganicElectronicFeaturizer(
                include_wt=self.include_wt if self.include_fractions else False,
                include_descriptors=self.include_electronic,
            )
            df_e = self._elec_feat.fit_transform(formulas)
            if self.include_fractions:
                self.selected_elec_cols_ = list(df_e.columns)
            else:
                self.selected_elec_cols_ = [c for c in ELECTRONIC_FEATURE_NAMES if c in df_e.columns]
        else:
            self._elec_feat = None
            self.selected_elec_cols_ = []

        t_names = self._active_thermo_names()
        if t_names:
            comps = self._parse(formulas)
            mat = np.vstack(
                [
                    compute_thermo_delta_descriptors(
                        c,
                        include_t1=self.include_t1,
                        include_t2=self.include_t2,
                        include_t3=self.include_t3,
                    )
                    for c in comps
                ]
            )
            df_t = pd.DataFrame(mat, columns=t_names)
            self.selected_thermo_cols_ = [
                c for c in t_names if float(np.std(df_t[c].to_numpy(dtype=float))) > 1e-10
            ]
        else:
            self.selected_thermo_cols_ = []
        return self

    def transform(self, formulas: Sequence[str]) -> pd.DataFrame:
        parts: List[pd.DataFrame] = []
        if self._elec_feat is not None and self.selected_elec_cols_:
            df_e = self._elec_feat.transform(formulas)
            parts.append(df_e[self.selected_elec_cols_].reset_index(drop=True))

        t_names = self._active_thermo_names()
        if t_names and self.selected_thermo_cols_:
            comps = self._parse(formulas)
            mat = np.vstack(
                [
                    compute_thermo_delta_descriptors(
                        c,
                        include_t1=self.include_t1,
                        include_t2=self.include_t2,
                        include_t3=self.include_t3,
                    )
                    for c in comps
                ]
            )
            df_t = pd.DataFrame(mat, columns=t_names)
            parts.append(df_t[self.selected_thermo_cols_].reset_index(drop=True))

        if not parts:
            raise RuntimeError("ThermodynamicsFeaturizer has no active features; call fit() first.")
        out = pd.concat(parts, axis=1)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def fit_transform(self, formulas: Sequence[str]) -> pd.DataFrame:
        return self.fit(formulas).transform(formulas)
