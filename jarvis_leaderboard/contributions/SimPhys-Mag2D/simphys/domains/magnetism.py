"""Analytical 2D / octahedral transition-metal magnetism compositional descriptors for SimPhys.

Designed for composition-only magnetic moment prediction (requiring no crystal
structures, no candidate-material DFT calculations, and no material-level DFT
database lookups). Built from pure-element atomic tables, ionic charge balance,
octahedral crystal-field (t2g/eg) high-spin / low-spin electron-counting rules,
and qualitative Goodenough-Kanamori-Anderson (GKA) 90-degree superexchange rules.

Four modular physical blocks (42 descriptors total, zero NaNs):
- Block M1 (12 dims): Sublattice fractions (transition-metal, chalcogen/halide
  ligand, p-block spacer/dimer), transition-metal group & period indicators
  (3d/4d/5d), charge-balanced effective oxidation state of the substituted
  transition metal M2, and effective d-electron counts (d^n).
- Block M2 (12 dims): Octahedral crystal-field high-spin and low-spin unpaired
  electron counts, period-adapted spin-moment proxy (3d high-spin vs 4d/5d
  low-spin), free-atom Hund's-rule unpaired-electron count (2S), ferromagnetic (FM) and
  ferrimagnetic (FiM) coupling bounds (|u1 +/- u2|), and high-spin e_g occupancy.
- Block M3 (10 dims): GKA 90-degree superexchange proxies (t2g-t2g AFM overlap
  vs t2g-eg FM channel), qualitative elemental Stoner tendency, relativistic
  spin-orbit coupling scale (Z/24)^4, ligand-metal electronegativity difference,
  covalent radius mismatch, and first ionization energy.
- Block M4 (8 dims): p-block dimer valence-electron count and electron/hole
  doping deviation relative to isoelectronic group-14 dimers, dimer
  electronegativity/radius asymmetry, average atomic number, and heterodimer flag.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

from simphys.domains.electronic import (
    ELECTRONIC_FEATURE_NAMES,
    compute_electronic_descriptors,
)

warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. Pure-Element Atomic & Magnetism Reference Tables (Zero Fitted Parameters)
# =============================================================================

_LIGAND_ANIONS = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I"})
_HALIDES = frozenset({"F", "Cl", "Br", "I"})
_PBLOCK_SPACERS = frozenset(
    {"B", "Al", "Ga", "In", "Tl", "C", "Si", "Ge", "Sn", "Pb", "N", "P", "As", "Sb", "Bi"}
)

# Neutral free-atom ground-state Hund's rule unpaired electron count (2S)
_FREE_ATOM_UNPAIRED: Dict[str, float] = {
    "Sc": 1.0, "Ti": 2.0, "V": 3.0, "Cr": 6.0, "Mn": 5.0, "Fe": 4.0, "Co": 3.0, "Ni": 2.0, "Cu": 1.0, "Zn": 0.0,
    "Y": 1.0, "Zr": 2.0, "Nb": 5.0, "Mo": 6.0, "Tc": 5.0, "Ru": 4.0, "Rh": 3.0, "Pd": 0.0, "Ag": 1.0, "Cd": 0.0,
    "Hf": 2.0, "Ta": 3.0, "W": 4.0, "Re": 5.0, "Os": 4.0, "Ir": 3.0, "Pt": 2.0, "Au": 1.0, "Hg": 0.0,
}

# Heuristic pure-element Stoner exchange tendency scale (eV-scale proxy inspired by
# Janak 1977 trends across 3d/4d/5d transition metals; used as a relative physical proxy
# rather than a single-source experimental constant table).
_STONER_I_EV: Dict[str, float] = {
    "Sc": 0.52, "Ti": 0.58, "V": 0.65, "Cr": 0.76, "Mn": 0.82, "Fe": 0.92, "Co": 0.99, "Ni": 1.01, "Cu": 0.40, "Zn": 0.10,
    "Y": 0.40, "Zr": 0.44, "Nb": 0.48, "Mo": 0.52, "Tc": 0.56, "Ru": 0.60, "Rh": 0.65, "Pd": 0.70, "Ag": 0.25, "Cd": 0.05,
    "Hf": 0.35, "Ta": 0.38, "W": 0.42, "Re": 0.46, "Os": 0.50, "Ir": 0.54, "Pt": 0.60, "Au": 0.20, "Hg": 0.05,
}

# Cordero et al. (2008) covalent radii fallback (Angstrom)
_COV_RADIUS_FALLBACK: Dict[str, float] = {
    "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.50, "Fe": 1.42, "Co": 1.38, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "Hf": 1.75, "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32,
    "B": 0.84, "Al": 1.21, "Ga": 1.22, "In": 1.42, "Tl": 1.45,
    "C": 0.76, "Si": 1.11, "Ge": 1.20, "Sn": 1.39, "Pb": 1.46,
    "N": 0.71, "P": 1.07, "As": 1.19, "Sb": 1.39, "Bi": 1.48,
    "O": 0.66, "S": 1.05, "Se": 1.20, "Te": 1.38, "F": 0.57, "Cl": 1.02, "Br": 1.20, "I": 1.39,
}

M1_FEATURE_NAMES: List[str] = [
    "mag_tm_total_frac",
    "mag_ligand_frac",
    "mag_pblock_frac",
    "mag_m1_group",
    "mag_m2_group",
    "mag_m2_row",
    "mag_m2_is_3d",
    "mag_m2_is_4d",
    "mag_m2_is_5d",
    "mag_m2_eff_ox",
    "mag_m2_dn_eff",
    "mag_tm_dn_sum",
]

M2_FEATURE_NAMES: List[str] = [
    "mag_m1_u_hs",
    "mag_m2_u_hs",
    "mag_m2_u_ls",
    "mag_m2_u_period_adapt",
    "mag_m2_u_free_atom",
    "mag_mu_fm_hs",
    "mag_mu_fim_hs",
    "mag_mu_fm_ls",
    "mag_mu_fim_ls",
    "mag_mu_fm_adapt",
    "mag_mu_fim_adapt",
    "mag_m2_eg_hs_occ",
]

M3_FEATURE_NAMES: List[str] = [
    "mag_m2_t2g_fill",
    "mag_gka_90_afm_proxy",
    "mag_gka_90_fm_proxy",
    "mag_m2_stoner_I_proxy",
    "mag_m2_soc_scale",
    "mag_m2_eneg",
    "mag_m2_ligand_eneg_diff",
    "mag_m2_cov_radius",
    "mag_m1_m2_radius_diff",
    "mag_m2_ie1",
]

M4_FEATURE_NAMES: List[str] = [
    "mag_p_vec_sum",
    "mag_p_doping_delta",
    "mag_p_eneg_mean",
    "mag_p_eneg_diff",
    "mag_p_radius_mean",
    "mag_p_radius_diff",
    "mag_p_z_mean",
    "mag_is_hetero_dimer",
]

MAGNETISM_FEATURE_NAMES: List[str] = (
    M1_FEATURE_NAMES + M2_FEATURE_NAMES + M3_FEATURE_NAMES + M4_FEATURE_NAMES
)


def _is_d_block_tm(symbol: str) -> bool:
    e = Element(symbol)
    z = int(e.Z)
    return (21 <= z <= 30) or (39 <= z <= 48) or (72 <= z <= 80)


@lru_cache(maxsize=128)
def _elem_mag_props(symbol: str) -> Dict[str, float]:
    e = Element(symbol)
    z = float(e.Z)
    group = float(e.group)
    row = float(e.row)
    eneg = float(e.X) if (e.X is not None and math.isfinite(float(e.X))) else 1.8
    r = _COV_RADIUS_FALLBACK.get(
        symbol,
        float(e.atomic_radius_calculated or e.atomic_radius or 1.45),
    )
    ie1 = float(e.ionization_energy) if (e.ionization_energy is not None and math.isfinite(float(e.ionization_energy))) else 7.5
    p_vec = group - 10.0 if group >= 13.0 else group
    return {
        "Z": z,
        "group": group,
        "row": row,
        "eneg": eneg,
        "radius": r,
        "ie1": ie1,
        "p_vec": p_vec,
        "free_u": _FREE_ATOM_UNPAIRED.get(symbol, 0.0),
        "stoner_I": _STONER_I_EV.get(symbol, 0.30),
        "is_tm": 1.0 if _is_d_block_tm(symbol) else 0.0,
    }


def _oct_unpaired_hs(dn: float) -> float:
    """Smooth piecewise-linear octahedral high-spin unpaired electrons for d^n."""
    n = float(np.clip(dn, 0.0, 10.0))
    return n if n <= 5.0 else (10.0 - n)


def _oct_unpaired_ls(dn: float) -> float:
    """Smooth piecewise-linear octahedral low-spin unpaired electrons for d^n."""
    n = float(np.clip(dn, 0.0, 10.0))
    if n <= 3.0:
        return n
    if n <= 6.0:
        return 6.0 - n
    if n <= 8.0:
        return n - 6.0
    return 10.0 - n


def _oct_eg_hs_occ(dn: float) -> float:
    """High-spin octahedral e_g occupancy for d^n (0..4)."""
    n = float(np.clip(dn, 0.0, 10.0))
    if n <= 3.0:
        return 0.0
    if n <= 5.0:
        return n - 3.0
    if n <= 8.0:
        return 2.0
    return 2.0 + (n - 8.0)


def _oct_t2g_hs_occ(dn: float) -> float:
    """High-spin octahedral t_2g occupancy for d^n (0..6)."""
    n = float(np.clip(dn, 0.0, 10.0))
    if n <= 3.0:
        return n
    if n <= 5.0:
        return 3.0
    if n <= 8.0:
        return 3.0 + (n - 5.0)
    return 6.0


def extract_primary_tm_substituent(formula: str) -> str:
    """Identify the substituted transition-metal element M (for GroupKFold by M)."""
    comp = Composition(str(formula).strip())
    amts = {str(k): float(v) for k, v in comp.get_el_amt_dict().items()}
    tms = [s for s in sorted(amts.keys()) if _is_d_block_tm(s)]
    if not tms:
        return "NONE"
    non_cr = [s for s in tms if s != "Cr"]
    if non_cr:
        # Sort by amount descending, then symbol for determinism
        non_cr.sort(key=lambda s: (-amts[s], s))
        return non_cr[0]
    return "Cr"


def compute_magnetism_descriptors(
    comp: Optional[Composition],
    *,
    include_m1: bool = True,
    include_m2: bool = True,
    include_m3: bool = True,
    include_m4: bool = True,
) -> np.ndarray:
    """Compute the 42-dimensional analytical magnetism vector for a Composition."""
    n_expected = (
        (len(M1_FEATURE_NAMES) if include_m1 else 0)
        + (len(M2_FEATURE_NAMES) if include_m2 else 0)
        + (len(M3_FEATURE_NAMES) if include_m3 else 0)
        + (len(M4_FEATURE_NAMES) if include_m4 else 0)
    )
    if comp is None or len(comp.elements) == 0:
        return np.zeros(n_expected, dtype=np.float64)

    amts = {str(k): float(v) for k, v in comp.get_el_amt_dict().items() if float(v) > 0.0}
    total_atoms = max(sum(amts.values()), 1e-12)
    fmap = {s: a / total_atoms for s, a in amts.items()}

    tm_items = [(s, amts[s]) for s in sorted(amts.keys()) if _is_d_block_tm(s)]
    lig_items = [(s, amts[s]) for s in sorted(amts.keys()) if s in _LIGAND_ANIONS]
    p_items = [(s, amts[s]) for s in sorted(amts.keys()) if s in _PBLOCK_SPACERS]

    tm_total_amt = sum(a for _, a in tm_items)
    lig_total_amt = sum(a for _, a in lig_items)
    p_total_amt = sum(a for _, a in p_items)

    tm_frac = tm_total_amt / total_atoms
    lig_frac = lig_total_amt / total_atoms
    p_frac = p_total_amt / total_atoms

    # Partition transition-metal sublattice into host M1 (Cr if present) and substituent M2
    if not tm_items:
        m1_sym, m2_sym = "Cr", "Cr"
    elif "Cr" in amts:
        m1_sym = "Cr"
        non_cr = [(s, a) for s, a in tm_items if s != "Cr"]
        if non_cr:
            non_cr.sort(key=lambda x: (-x[1], x[0]))
            m2_sym = non_cr[0][0]
        else:
            m2_sym = "Cr"
    else:
        ordered = sorted(tm_items, key=lambda x: (-x[1], x[0]))
        m1_sym = ordered[0][0]
        m2_sym = ordered[1][0] if len(ordered) >= 2 else ordered[0][0]

    p1 = _elem_mag_props(m1_sym)
    p2 = _elem_mag_props(m2_sym)

    # Normalize formula stoichiometry to a 2-TM-site formula unit when TM is present
    # (for Cr M X1 X2 Te6, scale == 1.0 exactly)
    scale = (2.0 / tm_total_amt) if tm_total_amt > 1e-9 else 1.0

    # Formal anion negative charge demand per 2-TM unit
    q_anion = 0.0
    lig_eneg_sum = 0.0
    for s, a in lig_items:
        q_anion += (1.0 if s in _HALIDES else 2.0) * (a * scale)
        lig_eneg_sum += _elem_mag_props(s)["eneg"] * a
    lig_eneg_mean = (lig_eneg_sum / lig_total_amt) if lig_total_amt > 1e-9 else 2.1

    # Formal p-block dimer positive charge contribution: each p-block atom forms one
    # homonuclear/heteronuclear single dimer bond (-1 e), contributing (p_vec - 1) to ligand bonding
    q_pblock = 0.0
    p_vec_sum = 0.0
    p_scaled_count = 0.0
    for s, a in p_items:
        a_sc = a * scale
        pv = _elem_mag_props(s)["p_vec"]
        q_pblock += max(pv - 1.0, 0.0) * a_sc
        p_vec_sum += pv * a_sc
        p_scaled_count += a_sc

    # Effective oxidation states of M1 and M2 via charge neutrality
    q_tm_total = max(q_anion - q_pblock, 0.0)
    if m1_sym == "Cr":
        m1_ox = 3.0
        m2_ox = float(np.clip(q_tm_total - m1_ox, 0.0, 7.0))
    else:
        m1_ox = float(np.clip(0.5 * q_tm_total, 0.0, 7.0))
        m2_ox = m1_ox

    m1_dn = float(np.clip(p1["group"] - m1_ox, 0.0, 10.0))
    m2_dn = float(np.clip(p2["group"] - m2_ox, 0.0, 10.0))

    m2_is_3d = 1.0 if p2["row"] == 4.0 else 0.0
    m2_is_4d = 1.0 if p2["row"] == 5.0 else 0.0
    m2_is_5d = 1.0 if p2["row"] == 6.0 else 0.0

    m1_block = [
        tm_frac,
        lig_frac,
        p_frac,
        p1["group"],
        p2["group"],
        p2["row"],
        m2_is_3d,
        m2_is_4d,
        m2_is_5d,
        m2_ox,
        m2_dn,
        m1_dn + m2_dn,
    ]

    # Block M2: Crystal-field high/low-spin unpaired electrons & FM/FiM bounds
    u1_hs = _oct_unpaired_hs(m1_dn)
    u2_hs = _oct_unpaired_hs(m2_dn)
    u2_ls = _oct_unpaired_ls(m2_dn)
    # 3d transition metals in weak-field Te octahedra favor high spin; 4d/5d favor low spin
    u2_adapt = u2_hs if m2_is_3d > 0.5 else u2_ls

    mu_fm_hs = u1_hs + u2_hs
    mu_fim_hs = abs(u1_hs - u2_hs)
    mu_fm_ls = u1_hs + u2_ls
    mu_fim_ls = abs(u1_hs - u2_ls)
    mu_fm_adapt = u1_hs + u2_adapt
    mu_fim_adapt = abs(u1_hs - u2_adapt)
    m2_eg_hs = _oct_eg_hs_occ(m2_dn)

    m2_block = [
        u1_hs,
        u2_hs,
        u2_ls,
        u2_adapt,
        p2["free_u"],
        mu_fm_hs,
        mu_fim_hs,
        mu_fm_ls,
        mu_fim_ls,
        mu_fm_adapt,
        mu_fim_adapt,
        m2_eg_hs,
    ]

    # Block M3: GKA 90-deg superexchange proxies, Stoner & relativistic SOC scale
    m2_t2g = _oct_t2g_hs_occ(m2_dn) if m2_is_3d > 0.5 else min(m2_dn, 6.0)
    # Direct t2g-t2g AFM overlap peaks when M2 has half-filled t2g (3 electrons)
    t2g_unpaired = m2_t2g if m2_t2g <= 3.0 else max(0.0, 6.0 - m2_t2g)
    gka_afm = (t2g_unpaired / 3.0) * (1.0 if m2_is_3d > 0.5 else 0.7)
    # 90-deg Cr(t2g^3)-Te-M2(e_g) FM superexchange channel (empty or half-filled e_g)
    eg_vac_or_half = max(0.0, 1.0 - abs(m2_eg_hs - 1.0) / 2.0) if m2_dn >= 1.0 else 0.0
    gka_fm = eg_vac_or_half * (1.0 if m2_is_3d > 0.5 else 0.5)

    soc_scale = (p2["Z"] / 24.0) ** 4  # Z^4 relativistic SOC scaling normalized to Cr (Z=24)
    m2_lig_eneg_diff = abs(lig_eneg_mean - p2["eneg"])
    m1_m2_r_diff = p2["radius"] - p1["radius"]

    m3_block = [
        m2_t2g,
        gka_afm,
        gka_fm,
        p2["stoner_I"],
        soc_scale,
        p2["eneg"],
        m2_lig_eneg_diff,
        p2["radius"],
        m1_m2_r_diff,
        p2["ie1"],
    ]

    # Block M4: p-block dimer valence doping & asymmetry
    p_doping_delta = p_vec_sum - 4.0 * p_scaled_count
    if p_items:
        p_weights = np.array([a for _, a in p_items], dtype=float)
        p_weights /= max(float(np.sum(p_weights)), 1e-12)
        p_enegs = np.array([_elem_mag_props(s)["eneg"] for s, _ in p_items], dtype=float)
        p_rads = np.array([_elem_mag_props(s)["radius"] for s, _ in p_items], dtype=float)
        p_zs = np.array([_elem_mag_props(s)["Z"] for s, _ in p_items], dtype=float)

        p_eneg_mean = float(np.dot(p_weights, p_enegs))
        p_eneg_diff = float(np.max(p_enegs) - np.min(p_enegs))
        p_rad_mean = float(np.dot(p_weights, p_rads))
        p_rad_diff = float(np.max(p_rads) - np.min(p_rads))
        p_z_mean = float(np.dot(p_weights, p_zs))
        is_hetero_dimer = 1.0 if len(p_items) >= 2 else 0.0
    else:
        p_eneg_mean = 0.0
        p_eneg_diff = 0.0
        p_rad_mean = 0.0
        p_rad_diff = 0.0
        p_z_mean = 0.0
        is_hetero_dimer = 0.0

    m4_block = [
        p_vec_sum,
        p_doping_delta,
        p_eneg_mean,
        p_eneg_diff,
        p_rad_mean,
        p_rad_diff,
        p_z_mean,
        is_hetero_dimer,
    ]

    out: List[float] = []
    if include_m1:
        out.extend(m1_block)
    if include_m2:
        out.extend(m2_block)
    if include_m3:
        out.extend(m3_block)
    if include_m4:
        out.extend(m4_block)

    arr = np.asarray(out, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, 0.0)


class MagnetismFeaturizer:
    """Modular analytical magnetism (+ optional electronic & atomic fractions) featurizer.

    Zero-variance filters and elemental vocabularies are fitted strictly on training
    formulas passed to `fit()`. Output column ordering is deterministic:
    `[Electronic157 (if enabled), Magnetism42 (if enabled), el_at_* (if enabled)]`.
    """

    def __init__(
        self,
        *,
        include_electronic: bool = False,
        include_m1: bool = True,
        include_m2: bool = True,
        include_m3: bool = True,
        include_m4: bool = True,
        include_fractions: bool = True,
    ) -> None:
        self.include_electronic = bool(include_electronic)
        self.include_m1 = bool(include_m1)
        self.include_m2 = bool(include_m2)
        self.include_m3 = bool(include_m3)
        self.include_m4 = bool(include_m4)
        self.include_fractions = bool(include_fractions)

        self.selected_elec_cols_: List[str] = []
        self.selected_mag_cols_: List[str] = []
        self.elements_: List[str] = []

    def _active_mag_names(self) -> List[str]:
        names: List[str] = []
        if self.include_m1:
            names.extend(M1_FEATURE_NAMES)
        if self.include_m2:
            names.extend(M2_FEATURE_NAMES)
        if self.include_m3:
            names.extend(M3_FEATURE_NAMES)
        if self.include_m4:
            names.extend(M4_FEATURE_NAMES)
        return names

    @staticmethod
    def _parse(formulas: Sequence[str | Composition]) -> List[Optional[Composition]]:
        out: List[Optional[Composition]] = []
        for f in formulas:
            if isinstance(f, Composition):
                out.append(f)
            else:
                try:
                    c = Composition(str(f).strip())
                    out.append(c if len(c.elements) > 0 else None)
                except Exception:
                    out.append(None)
        return out

    def _encode_fractions(self, comps: Sequence[Optional[Composition]]) -> pd.DataFrame:
        el_to_i = {sym: idx for idx, sym in enumerate(self.elements_)}
        mat = np.zeros((len(comps), len(self.elements_)), dtype=np.float32)
        for row_i, comp in enumerate(comps):
            if comp is None:
                continue
            fc = comp.fractional_composition
            for el_sym, amt in fc.get_el_amt_dict().items():
                j = el_to_i.get(str(el_sym))
                if j is not None:
                    mat[row_i, j] = float(amt)
        return pd.DataFrame(mat, columns=[f"el_at_{s}" for s in self.elements_])

    def fit(self, formulas: Sequence[str | Composition]) -> "MagnetismFeaturizer":
        comps = self._parse(formulas)

        if self.include_electronic:
            mat_e = np.vstack(
                [
                    compute_electronic_descriptors(c)
                    if c is not None
                    else np.zeros(len(ELECTRONIC_FEATURE_NAMES), dtype=np.float64)
                    for c in comps
                ]
            )
            df_e = pd.DataFrame(mat_e, columns=ELECTRONIC_FEATURE_NAMES)
            self.selected_elec_cols_ = [
                c for c in ELECTRONIC_FEATURE_NAMES if float(np.std(df_e[c].to_numpy(dtype=float))) > 1e-10
            ]
        else:
            self.selected_elec_cols_ = []

        mag_names = self._active_mag_names()
        if mag_names:
            mat_m = np.vstack(
                [
                    compute_magnetism_descriptors(
                        c,
                        include_m1=self.include_m1,
                        include_m2=self.include_m2,
                        include_m3=self.include_m3,
                        include_m4=self.include_m4,
                    )
                    for c in comps
                ]
            )
            df_m = pd.DataFrame(mat_m, columns=mag_names)
            self.selected_mag_cols_ = [
                c for c in mag_names if float(np.std(df_m[c].to_numpy(dtype=float))) > 1e-10
            ]
        else:
            self.selected_mag_cols_ = []

        if self.include_fractions:
            self.elements_ = sorted({str(el) for c in comps if c is not None for el in c.elements})
        else:
            self.elements_ = []
        return self

    def transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        comps = self._parse(formulas)
        parts: List[pd.DataFrame] = []

        if self.include_electronic and self.selected_elec_cols_:
            mat_e = np.vstack(
                [
                    compute_electronic_descriptors(c)
                    if c is not None
                    else np.zeros(len(ELECTRONIC_FEATURE_NAMES), dtype=np.float64)
                    for c in comps
                ]
            )
            df_e = pd.DataFrame(mat_e, columns=ELECTRONIC_FEATURE_NAMES)
            parts.append(df_e[self.selected_elec_cols_].reset_index(drop=True))

        mag_names = self._active_mag_names()
        if mag_names and self.selected_mag_cols_:
            mat_m = np.vstack(
                [
                    compute_magnetism_descriptors(
                        c,
                        include_m1=self.include_m1,
                        include_m2=self.include_m2,
                        include_m3=self.include_m3,
                        include_m4=self.include_m4,
                    )
                    for c in comps
                ]
            )
            df_m = pd.DataFrame(mat_m, columns=mag_names)
            parts.append(df_m[self.selected_mag_cols_].reset_index(drop=True))

        if self.include_fractions and self.elements_:
            parts.append(self._encode_fractions(comps))

        if not parts:
            raise RuntimeError("MagnetismFeaturizer has no active features; call fit() first.")
        out = pd.concat(parts, axis=1)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def fit_transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        return self.fit(formulas).transform(formulas)
