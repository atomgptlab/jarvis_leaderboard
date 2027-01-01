"""Analytical superconductivity compositional descriptors for SimPhys.

Designed for experimental superconducting critical temperature (Tc) prediction
strictly from nominal chemical formulas—requiring no crystal structures, no
candidate-material DFT calculations, and no material-level DFT database lookups.

Four modular physical blocks (57 descriptors total, zero NaNs):
- Block S1 (24 dims): Cuprate high-Tc proxies — charge-balanced effective Cu
  valence and hole doping p, YBCO-123-inspired empirical chain-plane charge
  partitioning approximation (p_plane = 0.16 + 0.75 * (v_Cu - 2.27), applied
  uniformly to 123/124-like RE-Ba-Cu-O stoichiometries), Presland-Tallon
  universal parabolic dome 1 - 82.6*(p_plane - 0.16)^2, n-type electron-doped
  dome, CuO2 layer-count proxy, heavy-metal charge-reservoir fractions
  (Hg/Tl/Bi/Pb), Attfield A-site cation radius variance sigma^2(r_A),
  composition-based pair-breaking proxy (Zn/Ni/Fe/Co/Mn/Pr relative to Cu),
  cuprate subfamily indicators (123/214/Bi/Tl/Hg), and non-Cu cation charge per
  Cu / oxygen-to-cation ratios.
- Block S2 (10 dims): Iron-based pnictide/chalcogenide physics & magnetic
  pair-breaking — Fe 3d filling shift around d^6, anion covalent radius proxy
  (Lee-plot tetrahedral height), 1111/122/11 family flags, 3d spin-moment proxy,
  and rare-earth 4f de Gennes factor (g_J - 1)^2 * J(J + 1).
- Block S3 (12 dims): Conventional BCS / McMillan / Matthias rules — valence
  electron concentration (e/a) and dual-peak distances (4.7 and 6.5), isotope
  mass proxies (<M^-1/2>, M_min^-1/2, harmonic mass), analytical Debye
  temperature proxy sqrt(B/M) * V_m^(1/6), light covalent phonon frameworks
  (B/C/N/H), and classic strong-coupling transition-metal fractions.
- Block S4 (11 dims): Chemical complexity, micro-doping perturbation, and
  non-superconductor (Tc=0) screening — mixing entropy, min/max stoichiometry
  and log micro-doping scale, weak-coupling noble/alkali metal flags, log mass
  dispersion, weighted elemental thermal conductivity, and archival unspecified-
  oxygen placeholder indicator (sc_o_unspecified).
"""

from __future__ import annotations

import math
import re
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
# 1. Pure-Element Experimental Reference Constants for Superconductivity Physics
# =============================================================================

# Standard formal oxidation states inside cuprate oxides (used for charge-balanced v_Cu)
_CUPRATE_OX: Dict[str, float] = {
    "O": -2.0, "F": -1.0, "Cl": -1.0, "Br": -1.0, "I": -1.0, "N": -3.0, "S": -2.0, "Se": -2.0,
    "H": 1.0, "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0, "Ag": 1.0, "Au": 1.0,
    "Be": 2.0, "Mg": 2.0, "Ca": 2.0, "Sr": 2.0, "Ba": 2.0, "Zn": 2.0, "Cd": 2.0, "Hg": 2.0,
    "B": 3.0, "Al": 3.0, "Ga": 3.0, "In": 3.0, "Tl": 3.0, "Sc": 3.0, "Y": 3.0,
    "La": 3.0, "Pr": 3.4, "Nd": 3.0, "Pm": 3.0, "Sm": 3.0, "Eu": 3.0, "Gd": 3.0,
    "Tb": 3.0, "Dy": 3.0, "Ho": 3.0, "Er": 3.0, "Tm": 3.0, "Yb": 3.0, "Lu": 3.0,
    "Ce": 4.0, "Th": 4.0, "Ti": 4.0, "Zr": 4.0, "Hf": 4.0, "Sn": 4.0, "Ge": 4.0, "Si": 4.0, "C": 4.0,
    "Pb": 3.0, "Bi": 3.0, "Sb": 3.0, "As": 3.0, "P": 5.0,
    "V": 5.0, "Nb": 5.0, "Ta": 5.0, "Mo": 6.0, "W": 6.0, "Re": 6.0, "Ru": 4.5, "Os": 5.0, "Ir": 4.0,
    "Cr": 3.0, "Mn": 3.0, "Fe": 3.0, "Co": 3.0, "Ni": 2.0, "Pd": 2.0, "Pt": 4.0,
}

# Representative 8/9-coordinated Shannon ionic radii (Angstrom) for cuprate A-site cations
_CUPRATE_ASITE_RAD: Dict[str, float] = {
    "Ba": 1.47, "Sr": 1.31, "Ca": 1.18, "La": 1.216, "Ce": 1.07, "Pr": 1.179,
    "Nd": 1.163, "Pm": 1.144, "Sm": 1.132, "Eu": 1.120, "Gd": 1.107, "Tb": 1.095,
    "Dy": 1.083, "Ho": 1.072, "Er": 1.062, "Tm": 1.052, "Yb": 1.042, "Lu": 1.032,
    "Y": 1.075, "K": 1.55, "Na": 1.24, "Rb": 1.63, "Cs": 1.78, "Li": 0.92, "Sc": 0.87,
}

# Rare-earth trivalent 4f de Gennes factors: (g_J - 1)^2 * J(J + 1)
# Classic Abrikosov-Gor'kov pair-breaking scale for localized 4f moments
_DE_GENNES_4F: Dict[str, float] = {
    "La": 0.00, "Ce": 0.18, "Pr": 0.80, "Nd": 1.84, "Pm": 3.20, "Sm": 4.46,
    "Eu": 0.00, "Gd": 15.75, "Tb": 10.50, "Dy": 7.08, "Ho": 4.50, "Er": 2.55,
    "Tm": 1.17, "Yb": 0.32, "Lu": 0.00,
}

# Approximate localized 3d spin-moment S(S+1) scale for magnetic pair-breaking
_SPIN_3D_S2: Dict[str, float] = {
    "Cr": 6.0, "Mn": 8.75, "Fe": 6.0, "Co": 3.75, "Ni": 2.0, "V": 1.75,
}

# Pure-element bulk modulus (GPa, CRC / Kittel / standard reference values) for Debye proxy
_BULK_MOD_GPA: Dict[str, float] = {
    "H": 0.2, "He": 0.01, "Li": 11.0, "Be": 130.0, "B": 320.0, "C": 33.0, "N": 1.0, "O": 1.0, "F": 0.5, "Ne": 0.5,
    "Na": 6.3, "Mg": 45.0, "Al": 76.0, "Si": 100.0, "P": 11.0, "S": 7.7, "Cl": 1.1, "Ar": 1.0,
    "K": 3.1, "Ca": 17.0, "Sc": 57.0, "Ti": 110.0, "V": 160.0, "Cr": 160.0, "Mn": 120.0, "Fe": 170.0,
    "Co": 180.0, "Ni": 180.0, "Cu": 140.0, "Zn": 70.0, "Ga": 56.0, "Ge": 75.0, "As": 22.0, "Se": 8.3, "Br": 1.9, "Kr": 1.5,
    "Rb": 2.5, "Sr": 12.0, "Y": 41.0, "Zr": 91.0, "Nb": 170.0, "Mo": 230.0, "Tc": 297.0, "Ru": 220.0,
    "Rh": 380.0, "Pd": 180.0, "Ag": 100.0, "Cd": 42.0, "In": 42.0, "Sn": 58.0, "Sb": 42.0, "Te": 65.0, "I": 7.7, "Xe": 2.0,
    "Cs": 1.6, "Ba": 9.6, "La": 28.0, "Ce": 22.0, "Pr": 29.0, "Nd": 32.0, "Pm": 33.0, "Sm": 38.0,
    "Eu": 8.3, "Gd": 38.0, "Tb": 39.0, "Dy": 41.0, "Ho": 40.0, "Er": 44.0, "Tm": 45.0, "Yb": 31.0, "Lu": 48.0,
    "Hf": 110.0, "Ta": 200.0, "W": 310.0, "Re": 370.0, "Os": 462.0, "Ir": 320.0, "Pt": 230.0, "Au": 180.0,
    "Hg": 25.0, "Tl": 43.0, "Pb": 46.0, "Bi": 31.0, "Po": 26.0, "At": 10.0, "Rn": 2.0,
    "Fr": 1.5, "Ra": 12.0, "Ac": 25.0, "Th": 54.0, "Pa": 157.0, "U": 100.0, "Np": 118.0, "Pu": 50.0, "Am": 30.0,
}

# Room-temperature elemental thermal conductivity (W / (m K), CRC Handbook)
_THERM_COND_WMK: Dict[str, float] = {
    "H": 0.18, "He": 0.15, "Li": 85.0, "Be": 200.0, "B": 27.0, "C": 140.0, "N": 0.026, "O": 0.027, "F": 0.028, "Ne": 0.049,
    "Na": 140.0, "Mg": 160.0, "Al": 235.0, "Si": 150.0, "P": 0.24, "S": 0.21, "Cl": 0.009, "Ar": 0.018,
    "K": 100.0, "Ca": 200.0, "Sc": 16.0, "Ti": 22.0, "V": 31.0, "Cr": 94.0, "Mn": 7.8, "Fe": 80.0,
    "Co": 100.0, "Ni": 91.0, "Cu": 400.0, "Zn": 120.0, "Ga": 29.0, "Ge": 60.0, "As": 50.0, "Se": 0.52, "Br": 0.12, "Kr": 0.009,
    "Rb": 58.0, "Sr": 35.0, "Y": 17.0, "Zr": 23.0, "Nb": 54.0, "Mo": 139.0, "Tc": 51.0, "Ru": 120.0,
    "Rh": 150.0, "Pd": 72.0, "Ag": 430.0, "Cd": 97.0, "In": 82.0, "Sn": 67.0, "Sb": 24.0, "Te": 3.0, "I": 0.45, "Xe": 0.006,
    "Cs": 36.0, "Ba": 18.0, "La": 13.0, "Ce": 11.0, "Pr": 13.0, "Nd": 17.0, "Pm": 15.0, "Sm": 13.0,
    "Eu": 14.0, "Gd": 11.0, "Tb": 11.0, "Dy": 11.0, "Ho": 16.0, "Er": 15.0, "Tm": 17.0, "Yb": 39.0, "Lu": 16.0,
    "Hf": 23.0, "Ta": 57.0, "W": 170.0, "Re": 48.0, "Os": 88.0, "Ir": 150.0, "Pt": 72.0, "Au": 320.0,
    "Hg": 8.3, "Tl": 46.0, "Pb": 35.0, "Bi": 8.0, "Po": 20.0, "At": 2.0, "Rn": 0.004,
    "Fr": 15.0, "Ra": 19.0, "Ac": 12.0, "Th": 54.0, "Pa": 47.0, "U": 27.0, "Np": 6.3, "Pu": 6.7, "Am": 10.0,
}

# Pure-element covalent radii (Angstrom, Cordero et al. 2008) for Fe-pnictide/chalcogenide anion height proxy
_COV_RAD_ANION: Dict[str, float] = {
    "P": 1.07, "As": 1.19, "Sb": 1.39, "S": 1.05, "Se": 1.20, "Te": 1.38, "O": 0.66, "N": 0.71,
}

_PNICT_CHALC = frozenset({"As", "P", "Se", "Te", "S"})
_CUPRATE_HEAVY_RESERVOIR = frozenset({"Hg", "Tl", "Bi", "Pb"})
_CUPRATE_HG_TL = frozenset({"Hg", "Tl"})
_CUPRATE_PAIRBREAK = frozenset({"Zn", "Ni", "Fe", "Co", "Mn", "Pr"})
_FE_122_SPACER = frozenset({"Ba", "Sr", "Ca", "K", "Na", "Rb", "Cs", "Eu"})
_BCS_STRONG_TM = frozenset({"Nb", "V", "Ta", "Ti", "Mo", "Re", "Tc", "Zr", "Hf"})
_COINAGE_NOBLE = frozenset({"Cu", "Ag", "Au"})
_ALKALI = frozenset({"Li", "Na", "K", "Rb", "Cs"})

S1_FEATURE_NAMES: List[str] = [
    "sc_is_cuprate",
    "sc_cu_frac",
    "sc_o_frac",
    "sc_o_to_cu_ratio",
    "sc_cu_valence",
    "sc_cu_hole_doping",
    "sc_cu_p_plane",
    "sc_presland_tallon_dome",
    "sc_cu_p_dist_opt",
    "sc_cu_electron_doped_dome",
    "sc_cu_n_layers_proxy",
    "sc_cu_layer_opt_proxy",
    "sc_cu_reservoir_heavy_frac",
    "sc_cu_hg_tl_frac",
    "sc_cu_a_site_r_mean",
    "sc_cu_a_site_r_var",
    "sc_cu_pairbreak_sub_ratio",
    "sc_cu_is_123",
    "sc_cu_is_214",
    "sc_cu_is_bi",
    "sc_cu_is_tl",
    "sc_cu_is_hg",
    "sc_cu_noncu_cat_charge_per_cu",
    "sc_o_to_cation_ratio",
]

S2_FEATURE_NAMES: List[str] = [
    "sc_is_iron_based",
    "sc_fe_frac",
    "sc_pnict_chalc_frac",
    "sc_fe_d_filling_shift",
    "sc_fe_anion_radius_mean",
    "sc_fe_1111_oxide_flag",
    "sc_fe_122_alkaline_flag",
    "sc_fe_chalc_flag",
    "sc_mag_3d_moment_proxy",
    "sc_mag_4f_degennes_proxy",
]

S3_FEATURE_NAMES: List[str] = [
    "sc_vec_mean",
    "sc_vec_std",
    "sc_matthias_dist_47",
    "sc_matthias_dist_65",
    "sc_matthias_peak_act",
    "sc_inv_sqrt_mass_mean",
    "sc_min_mass_inv_sqrt",
    "sc_harm_mass",
    "sc_debye_proxy",
    "sc_bcn_light_frac",
    "sc_h_frac",
    "sc_nb_v_ti_bcs_frac",
]

S4_FEATURE_NAMES: List[str] = [
    "sc_n_elements",
    "sc_mixing_entropy",
    "sc_max_frac",
    "sc_min_frac",
    "sc_log_min_frac",
    "sc_n_dopants_lt005",
    "sc_coinage_non_oxide_frac",
    "sc_alkali_non_sc_frac",
    "sc_mass_log_std",
    "sc_thermal_cond_wmean",
    "sc_o_unspecified",
]

SUPERCON_DELTA_FEATURE_NAMES: List[str] = (
    S1_FEATURE_NAMES + S2_FEATURE_NAMES + S3_FEATURE_NAMES + S4_FEATURE_NAMES
)


_RE_123_LANTHANIDE = frozenset(
    {"Y", "Gd", "Eu", "Sm", "Nd", "Dy", "Ho", "Er", "Yb", "Tm", "Lu", "Pr", "La"}
)


def _charge_balanced_cuprate_oxygen(amt_dict: Dict[str, float]) -> float:
    """Estimate charge-neutral oxygen stoichiometry for cuprates with unspecified O_y/O."""
    n_cu = float(amt_dict.get("Cu", 0.0))
    if n_cu <= 1e-9:
        return 1.0
    els = set(amt_dict.keys())
    is_123 = (
        "Ba" in els
        and bool(els & _RE_123_LANTHANIDE)
        and (n_cu / max(float(amt_dict.get("Ba", 0.0)), 1e-6) >= 1.2)
        and not bool(els & _CUPRATE_HEAVY_RESERVOIR)
    )
    target_v_cu = 2.27 if is_123 else 2.16
    cat_charge = target_v_cu * n_cu
    other_an_charge = 0.0
    for sym, amt in amt_dict.items():
        if sym in ("Cu", "O"):
            continue
        ox = _CUPRATE_OX.get(sym, 3.0)
        if ox >= 0.0:
            cat_charge += ox * float(amt)
        else:
            other_an_charge += (-ox) * float(amt)
    n_o = max(0.5 * (cat_charge - other_an_charge), 1.0)
    return float(n_o)


def clean_supercon_formula(formula: str) -> str:
    """Deterministically sanitize non-standard SuperCon formula strings (label-free).

    Handles known archival database formatting artifacts while preserving true
    stoichiometry:
      1. Inline negative-stoichiometry typos (e.g., ``Sm1Ba-1Cu3O6.94`` -> ``Sm1Ba1Cu3O6.94``);
      2. OCR '!' typo before digits (e.g., ``Y2C2Br0.5!1.5`` -> ``Y2C2Br0.5I1.5``);
      3. Trailing formal-charge / perturbation tags (e.g., ``+2``, ``+3``, ``=z``, ``-x``);
      4. Archival unspecified-oxygen cuprate suffixes (``...OY`` or bare trailing ``O``/``O1``
         when ``Cu >= 1.5``), replacing the spurious ``Y`` / ``O1`` placeholder with the
         charge-balanced cuprate oxygen stoichiometry;
      5. Stray non-formula punctuation.
    """
    s = str(formula).strip()
    s = re.sub(r"([A-Z][a-z]?)-([0-9.]+)", r"\1\2", s)
    s = re.sub(r"!(?=[0-9.])", "I", s)
    s = re.sub(r"[\+\-=]\s*(?:[0-9.]+|[a-z]+)$", "", s)
    s = re.sub(r"[^A-Za-z0-9.\(\)]", "", s)

    # Detect archival unspecified-oxygen suffix 'OY' (e.g., Eu1Ba2Cu3OY, Hg0.7Pb0.3Ba2Ca2Cu3OY)
    if s.endswith("OY") and "Cu" in s:
        base = s[:-2]
        try:
            c_base = Composition(base)
            ad = {str(k): float(v) for k, v in c_base.get_el_amt_dict().items()}
            if ad.get("Cu", 0.0) > 0.0:
                n_o = _charge_balanced_cuprate_oxygen(ad)
                return f"{base}O{n_o:.3f}"
        except Exception:
            pass

    # Detect bare trailing 'O' or 'O1' on multi-Cu cuprates (e.g., Bi2Sr2Ca1Cu2O, Y1Ba2Cu3O1)
    if (s.endswith("O") or s.endswith("O1")) and "Cu" in s:
        try:
            c_raw = Composition(s)
            ad = {str(k): float(v) for k, v in c_raw.get_el_amt_dict().items()}
            if ad.get("Cu", 0.0) >= 1.5 and ad.get("O", 0.0) <= 1.05:
                base = s[:-2] if s.endswith("O1") else s[:-1]
                n_o = _charge_balanced_cuprate_oxygen(ad)
                return f"{base}O{n_o:.3f}"
        except Exception:
            pass

    return s


def is_oxygen_unspecified_formula(formula: str) -> bool:
    """Return True if raw SuperCon formula uses an archival unspecified-oxygen placeholder."""
    s = str(formula).strip()
    s = re.sub(r"[\+\-=]\s*(?:[0-9.]+|[a-z]+)$", "", s)
    if s.endswith("OY") and "Cu" in s:
        return True
    if (s.endswith("O") or s.endswith("O1")) and "Cu" in s:
        try:
            ad = {str(k): float(v) for k, v in Composition(s).get_el_amt_dict().items()}
            if ad.get("Cu", 0.0) >= 1.5 and ad.get("O", 0.0) <= 1.05:
                return True
        except Exception:
            pass
    return False


def parse_supercon_composition(formula: str) -> Optional[Composition]:
    """Parse a nominal SuperCon chemical formula with clean archival oxygen & typo sanitization."""
    raw = str(formula).strip()
    cleaned = clean_supercon_formula(raw)
    # Prioritize sanitized string when archival OY/O1/typo sanitization changed the formula
    candidates = (cleaned, raw) if cleaned != raw else (raw,)
    for candidate in candidates:
        if not candidate:
            continue
        try:
            comp = Composition(candidate)
            if len(comp.elements) > 0:
                return comp
        except Exception:
            continue
    return None


@lru_cache(maxsize=128)
def _elem_sc_props(symbol: str) -> Dict[str, float]:
    """Cached pure-element atomic constants for superconductivity descriptors (zero NaNs)."""
    e = Element(symbol)
    mass = float(e.atomic_mass) if (e.atomic_mass is not None and float(e.atomic_mass) > 0) else 50.0

    # Total valence electron count (s + p + d outside noble-gas core, matching Matthias VEC convention)
    vec = 0.0
    try:
        # Transition metals: group number (3..12); main-group: group 1,2 -> 1,2; group 13..18 -> 3..8; f-block -> 3
        g = int(e.group)
        if e.is_lanthanoid or e.is_actinoid:
            vec = 3.0
        elif g <= 12:
            vec = float(g)
        else:
            vec = float(g - 10)
    except Exception:
        vec = 4.0

    # Molar / atomic volume in cm^3/mol (fallback from covalent radius)
    vm = None
    try:
        vm = float(e.molar_volume) if e.molar_volume is not None else None
    except Exception:
        vm = None
    if vm is None or not math.isfinite(vm) or vm <= 0.0:
        vm = 14.0

    bulk = _BULK_MOD_GPA.get(symbol, 50.0)
    k_th = _THERM_COND_WMK.get(symbol, 25.0)
    cu_ox = _CUPRATE_OX.get(symbol, 3.0)
    de_gennes = _DE_GENNES_4F.get(symbol, 0.0)
    spin_s2 = _SPIN_3D_S2.get(symbol, 0.0)
    asite_r = _CUPRATE_ASITE_RAD.get(symbol, 0.0)
    cov_an = _COV_RAD_ANION.get(symbol, 1.15)

    return {
        "mass": mass,
        "vec": vec,
        "vm": vm,
        "bulk": bulk,
        "k_th": k_th,
        "cu_ox": cu_ox,
        "de_gennes": de_gennes,
        "spin_s2": spin_s2,
        "asite_r": asite_r,
        "cov_an": cov_an,
    }


def compute_superconductivity_descriptors(
    comp: Optional[Composition],
    *,
    include_s1: bool = True,
    include_s2: bool = True,
    include_s3: bool = True,
    include_s4: bool = True,
    o_unspecified: bool = False,
) -> np.ndarray:
    """Compute modular S1 (24) + S2 (10) + S3 (12) + S4 (11) = 57 superconductivity descriptors."""
    expected_dim = (
        (24 if include_s1 else 0)
        + (10 if include_s2 else 0)
        + (12 if include_s3 else 0)
        + (11 if include_s4 else 0)
    )
    if comp is None or len(comp.elements) == 0:
        return np.zeros(expected_dim, dtype=float)

    at_raw = {str(el): float(amt) for el, amt in comp.fractional_composition.get_el_amt_dict().items() if float(amt) > 0}
    total = sum(at_raw.values())
    if total <= 0:
        return np.zeros(expected_dim, dtype=float)

    els = list(at_raw.keys())
    fracs = np.array([at_raw[e] / total for e in els], dtype=float)
    fmap = dict(zip(els, fracs))
    props = [_elem_sc_props(e) for e in els]
    el_set = set(els)

    # ------------------------------------------------------------------
    # Block S1: Cuprate high-Tc physics (with 123 chain-plane partitioning)
    # ------------------------------------------------------------------
    c_cu = fmap.get("Cu", 0.0)
    c_o = fmap.get("O", 0.0)
    is_cuprate = 1.0 if (c_cu > 0.02 and c_o > 0.15) else 0.0
    o_to_cu = min(c_o / c_cu, 12.0) if (is_cuprate > 0.5 and c_cu > 1e-6) else 0.0
    o_to_cat = min(c_o / max(1.0 - c_o, 1e-6), 8.0) if c_o > 0.0 else 0.0

    c_res_heavy = sum(fmap.get(e, 0.0) for e in _CUPRATE_HEAVY_RESERVOIR)
    c_hg_tl = sum(fmap.get(e, 0.0) for e in _CUPRATE_HG_TL)

    if is_cuprate > 0.5:
        cu_is_hg = 1.0 if "Hg" in el_set else 0.0
        cu_is_tl = 1.0 if ("Tl" in el_set and cu_is_hg < 0.5) else 0.0
        cu_is_bi = 1.0 if ("Bi" in el_set and cu_is_hg < 0.5 and cu_is_tl < 0.5) else 0.0
        cu_is_123 = (
            1.0
            if (
                cu_is_hg < 0.5
                and cu_is_tl < 0.5
                and cu_is_bi < 0.5
                and fmap.get("Ba", 0.0) > 0.04
                and bool(el_set & _RE_123_LANTHANIDE)
                and (c_cu / max(fmap.get("Ba", 0.0), 1e-6) >= 1.2)
            )
            else 0.0
        )
        cu_is_214 = (
            1.0
            if (
                cu_is_hg < 0.5
                and cu_is_tl < 0.5
                and cu_is_bi < 0.5
                and cu_is_123 < 0.5
                and bool(el_set & {"La", "Nd", "Pr", "Sm", "Eu", "Gd"})
                and (o_to_cu >= 3.2)
            )
            else 0.0
        )

        other_charge = sum(fmap[e] * _elem_sc_props(e)["cu_ox"] for e in els if e != "Cu")
        noncu_cat_charge_per_cu = float(
            np.clip(
                sum(fmap[e] * _elem_sc_props(e)["cu_ox"] for e in els if e != "Cu" and _elem_sc_props(e)["cu_ox"] > 0.0)
                / max(c_cu, 1e-6),
                0.0,
                12.0,
            )
        )
        cu_val = float(np.clip(-other_charge / c_cu, 0.5, 3.5))
        p_hole = cu_val - 2.0

        # Empirical chain-plane charge partitioning inspired by YBCO-123 (1/3 chain Cu,
        # optimal bulk v_Cu ~ 2.27 -> p_plane ~ 0.16; applied uniformly to 123/124-like
        # RE-Ba-Cu-O formulas—note that ideal YBCO-124 has double CuO chains, 1/2 chain Cu)
        if cu_is_123 > 0.5:
            p_plane = float(np.clip(0.16 + 0.75 * (cu_val - 2.27), -0.5, 0.8))
        else:
            p_plane = p_hole

        pt_dome = max(0.0, 1.0 - 82.6 * ((p_plane - 0.16) ** 2))
        p_dist_opt = abs(p_plane - 0.16)
        n_dome = max(0.0, 1.0 - 250.0 * ((p_plane + 0.15) ** 2))

        c_ca = fmap.get("Ca", 0.0)
        if c_res_heavy > 0.02:
            n_layers = float(np.clip(1.0 + c_ca / max(c_cu - c_ca, 0.22 * c_cu), 1.0, 6.0))
        elif cu_is_123 > 0.5:
            n_layers = 2.0
        else:
            n_layers = float(np.clip(1.0 + c_ca / max(c_cu, 1e-6), 1.0, 4.0))
        layer_opt = math.exp(-0.5 * (((n_layers - 3.0) / 1.3) ** 2))

        # Attfield A-site cation size mean and variance sigma^2(r_A)
        a_w = [fmap[e] for e in els if e in _CUPRATE_ASITE_RAD]
        a_r = [_CUPRATE_ASITE_RAD[e] for e in els if e in _CUPRATE_ASITE_RAD]
        if a_w and sum(a_w) > 1e-9:
            w_arr = np.array(a_w, dtype=float) / sum(a_w)
            r_arr = np.array(a_r, dtype=float)
            a_r_mean = float(np.dot(w_arr, r_arr))
            a_r_var = float(np.dot(w_arr, (r_arr - a_r_mean) ** 2))
        else:
            a_r_mean = 0.0
            a_r_var = 0.0

        c_pb = sum(fmap.get(e, 0.0) for e in _CUPRATE_PAIRBREAK)
        pb_ratio = min(c_pb / c_cu, 5.0)
    else:
        cu_val = 0.0
        p_hole = 0.0
        p_plane = 0.0
        pt_dome = 0.0
        p_dist_opt = 0.0
        n_dome = 0.0
        n_layers = 0.0
        layer_opt = 0.0
        a_r_mean = 0.0
        a_r_var = 0.0
        pb_ratio = 0.0
        cu_is_123 = 0.0
        cu_is_214 = 0.0
        cu_is_bi = 0.0
        cu_is_tl = 0.0
        cu_is_hg = 0.0
        noncu_cat_charge_per_cu = 0.0

    s1 = [
        is_cuprate,
        c_cu,
        c_o,
        o_to_cu,
        cu_val,
        p_hole,
        p_plane,
        pt_dome,
        p_dist_opt,
        n_dome,
        n_layers,
        layer_opt,
        c_res_heavy,
        c_hg_tl,
        a_r_mean,
        a_r_var,
        pb_ratio,
        cu_is_123,
        cu_is_214,
        cu_is_bi,
        cu_is_tl,
        cu_is_hg,
        noncu_cat_charge_per_cu,
        o_to_cat,
    ]

    # ------------------------------------------------------------------
    # Block S2: Iron-based superconductivity & magnetic pair-breaking
    # ------------------------------------------------------------------
    c_fe = fmap.get("Fe", 0.0)
    c_pc = sum(fmap.get(e, 0.0) for e in _PNICT_CHALC)
    is_iron_based = 1.0 if (c_fe > 0.05 and c_pc > 0.10) else 0.0

    if is_iron_based > 0.5:
        # Effective Fe-site transition metal pool (Fe + Co/Ni/Ru/Rh/Pd/Mn/Cr substitutions)
        tm_site_els = [e for e in els if e in ("Fe", "Co", "Ni", "Cu", "Zn", "Mn", "Cr", "Ru", "Rh", "Pd", "Ir", "Pt")]
        c_tm_site = sum(fmap[e] for e in tm_site_els)
        # Nominal anion charge: As/P = -3, Se/Te/S = -2, O = -2, F = -1
        an_q = (
            -3.0 * (fmap.get("As", 0.0) + fmap.get("P", 0.0))
            - 2.0 * (fmap.get("Se", 0.0) + fmap.get("Te", 0.0) + fmap.get("S", 0.0) + fmap.get("O", 0.0))
            - 1.0 * fmap.get("F", 0.0)
        )
        # Spacer cation charge
        sp_q = sum(
            fmap[e] * _elem_sc_props(e)["cu_ox"]
            for e in els
            if e not in tm_site_els and e not in ("As", "P", "Se", "Te", "S", "O", "F", "H")
        ) + 1.0 * fmap.get("H", 0.0)
        # Average valence electron count on the Fe-site relative to Fe2+ (d^6 -> 8 - 2 = 6)
        avg_tm_vec = sum(fmap[e] * _elem_sc_props(e)["vec"] for e in tm_site_els) / max(c_tm_site, 1e-6)
        eff_tm_ox = -(an_q + sp_q) / max(c_tm_site, 1e-6)
        fe_d_shift = float(np.clip((avg_tm_vec - eff_tm_ox) - 6.0, -2.0, 2.0))

        pc_w = [fmap[e] for e in els if e in _PNICT_CHALC]
        pc_r = [_COV_RAD_ANION[e] for e in els if e in _PNICT_CHALC]
        fe_an_r = float(np.dot(pc_w, pc_r) / sum(pc_w)) if sum(pc_w) > 1e-9 else 0.0

        fe_1111 = 1.0 if ("O" in el_set and (el_set & {"As", "P"})) else 0.0
        fe_122 = 1.0 if (bool(el_set & _FE_122_SPACER) and (el_set & {"As", "P"}) and "O" not in el_set) else 0.0
        fe_chalc = 1.0 if bool(el_set & {"Se", "Te", "S"}) else 0.0
    else:
        fe_d_shift = 0.0
        fe_an_r = 0.0
        fe_1111 = 0.0
        fe_122 = 0.0
        fe_chalc = 0.0

    mag_3d = float(sum(fi * p["spin_s2"] for fi, p in zip(fracs, props)))
    mag_4f_dg = float(sum(fi * p["de_gennes"] for fi, p in zip(fracs, props)))

    s2 = [
        is_iron_based,
        c_fe,
        c_pc,
        fe_d_shift,
        fe_an_r,
        fe_1111,
        fe_122,
        fe_chalc,
        mag_3d,
        mag_4f_dg,
    ]

    # ------------------------------------------------------------------
    # Block S3: Conventional BCS, Matthias e/a rules & Debye proxy
    # ------------------------------------------------------------------
    vec_arr = np.array([p["vec"] for p in props], dtype=float)
    vec_mean = float(np.dot(fracs, vec_arr))
    vec_std = float(np.sqrt(max(0.0, float(np.dot(fracs, (vec_arr - vec_mean) ** 2)))))
    d47 = abs(vec_mean - 4.7)
    d65 = abs(vec_mean - 6.5)
    matthias_act = max(math.exp(-0.5 * ((d47 / 0.55) ** 2)), 0.85 * math.exp(-0.5 * ((d65 / 0.55) ** 2)))

    mass_arr = np.array([p["mass"] for p in props], dtype=float)
    inv_sqrt_m = float(np.dot(fracs, 1.0 / np.sqrt(np.maximum(mass_arr, 1.0))))
    min_m_inv_sqrt = float(1.0 / math.sqrt(max(float(np.min(mass_arr)), 1.0)))
    harm_m = float(1.0 / max(float(np.dot(fracs, 1.0 / np.maximum(mass_arr, 1.0))), 1e-9))

    bulk_mean = float(np.dot(fracs, np.array([p["bulk"] for p in props], dtype=float)))
    vm_mean = float(np.dot(fracs, np.array([p["vm"] for p in props], dtype=float)))
    mass_mean = float(np.dot(fracs, mass_arr))
    # Analytical Debye temperature scale proxy (proportional to (B / M)^(1/2) * V_m^(1/6))
    debye_proxy = math.sqrt(max(bulk_mean, 0.1) / max(mass_mean, 1.0)) * (max(vm_mean, 1.0) ** (1.0 / 6.0))

    bcn_frac = float(sum(fmap.get(e, 0.0) for e in ("B", "C", "N")))
    h_frac = float(fmap.get("H", 0.0))
    bcs_tm_frac = float(sum(fmap.get(e, 0.0) for e in _BCS_STRONG_TM))

    s3 = [
        vec_mean,
        vec_std,
        d47,
        d65,
        matthias_act,
        inv_sqrt_m,
        min_m_inv_sqrt,
        harm_m,
        debye_proxy,
        bcn_frac,
        h_frac,
        bcs_tm_frac,
    ]

    # ------------------------------------------------------------------
    # Block S4: Complexity, micro-doping perturbation & non-SC screening
    # ------------------------------------------------------------------
    n_el = float(len(els))
    mix_ent = float(-np.sum(fracs * np.log(np.maximum(fracs, 1e-12))))
    max_f = float(np.max(fracs))
    min_f = float(np.min(fracs))
    log_min_f = float(-math.log(max(min_f, 1e-4)))
    n_dopants = float(np.sum(fracs < 0.05))

    coinage_non_ox = float(sum(fmap.get(e, 0.0) for e in _COINAGE_NOBLE)) if c_o < 0.10 else 0.0
    alkali_non_sc = (
        float(sum(fmap.get(e, 0.0) for e in _ALKALI))
        if (is_cuprate < 0.5 and is_iron_based < 0.5 and fmap.get("C", 0.0) < 0.30)
        else 0.0
    )

    log_m = np.log(np.maximum(mass_arr, 1.0))
    log_m_mean = float(np.dot(fracs, log_m))
    mass_log_std = float(np.sqrt(max(0.0, float(np.dot(fracs, (log_m - log_m_mean) ** 2)))))
    k_th_wmean = float(np.dot(fracs, np.array([p["k_th"] for p in props], dtype=float)))

    s4 = [
        n_el,
        mix_ent,
        max_f,
        min_f,
        log_min_f,
        n_dopants,
        coinage_non_ox,
        alkali_non_sc,
        mass_log_std,
        k_th_wmean,
        1.0 if o_unspecified else 0.0,
    ]

    out: List[float] = []
    if include_s1:
        out.extend(s1)
    if include_s2:
        out.extend(s2)
    if include_s3:
        out.extend(s3)
    if include_s4:
        out.extend(s4)

    arr = np.asarray(out, dtype=float)
    return np.where(np.isfinite(arr), arr, 0.0)


class SuperconductivityFeaturizer:
    """Modular superconductivity + electronic/thermochemical featurizer (fit/transform API).

    Zero-variance filters and optional elemental vocabularies are fitted strictly
    on the training split passed to `fit()`. Automatically sanitizes archival
    SuperCon formula strings via `clean_supercon_formula()`.
    """

    def __init__(
        self,
        *,
        include_electronic: bool = True,
        include_thermo: bool = False,
        include_s1: bool = True,
        include_s2: bool = True,
        include_s3: bool = True,
        include_s4: bool = True,
        include_fractions: bool = False,
        include_wt: bool = False,
    ) -> None:
        self.include_electronic = bool(include_electronic)
        self.include_thermo = bool(include_thermo)
        self.include_s1 = bool(include_s1)
        self.include_s2 = bool(include_s2)
        self.include_s3 = bool(include_s3)
        self.include_s4 = bool(include_s4)
        self.include_fractions = bool(include_fractions)
        self.include_wt = bool(include_wt)

        self.selected_elec_cols_: List[str] = []
        self.selected_thermo_cols_: List[str] = []
        self.selected_sc_cols_: List[str] = []
        self.elements_: List[str] = []

    def _active_sc_names(self) -> List[str]:
        names: List[str] = []
        if self.include_s1:
            names.extend(S1_FEATURE_NAMES)
        if self.include_s2:
            names.extend(S2_FEATURE_NAMES)
        if self.include_s3:
            names.extend(S3_FEATURE_NAMES)
        if self.include_s4:
            names.extend(S4_FEATURE_NAMES)
        return names

    @staticmethod
    def _parse_list(formulas: Sequence[str | Composition]) -> Tuple[List[Optional[Composition]], List[bool]]:
        comps: List[Optional[Composition]] = []
        o_unspec: List[bool] = []
        for f in formulas:
            if isinstance(f, Composition):
                comps.append(f)
                o_unspec.append(False)
                continue
            raw = str(f).strip()
            o_unspec.append(is_oxygen_unspecified_formula(raw))
            comps.append(parse_supercon_composition(raw))
        return comps, o_unspec

    def _encode_fractions(self, comps: Sequence[Optional[Composition]]) -> pd.DataFrame:
        el_to_i = {sym: idx for idx, sym in enumerate(self.elements_)}
        n = len(comps)
        n_el = len(self.elements_)
        at_mat = np.zeros((n, n_el), dtype=np.float32)
        wt_mat = np.zeros((n, n_el), dtype=np.float32) if self.include_wt else None

        for row_i, comp in enumerate(comps):
            if comp is None or len(comp.elements) == 0:
                continue
            fc = comp.fractional_composition
            for el_sym, amt in fc.get_el_amt_dict().items():
                j = el_to_i.get(str(el_sym))
                if j is not None:
                    at_mat[row_i, j] = float(amt)
            if wt_mat is not None:
                for el in comp.elements:
                    j = el_to_i.get(str(el))
                    if j is not None:
                        wt_mat[row_i, j] = float(comp.get_wt_fraction(el))

        cols = [f"el_at_{s}" for s in self.elements_]
        if wt_mat is not None:
            cols.extend(f"el_wt_{s}" for s in self.elements_)
            mat = np.hstack([at_mat, wt_mat])
        else:
            mat = at_mat
        return pd.DataFrame(mat, columns=cols)

    def fit(self, formulas: Sequence[str | Composition]) -> "SuperconductivityFeaturizer":
        comps, o_unspec = self._parse_list(formulas)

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

        if self.include_thermo:
            from simphys.domains.thermodynamics import (
                THERMO_DELTA_FEATURE_NAMES,
                compute_thermo_delta_descriptors,
            )

            mat_t = np.vstack(
                [compute_thermo_delta_descriptors(c, include_t1=True, include_t2=True, include_t3=True) for c in comps]
            )
            df_t = pd.DataFrame(mat_t, columns=THERMO_DELTA_FEATURE_NAMES)
            self.selected_thermo_cols_ = [
                c for c in THERMO_DELTA_FEATURE_NAMES if float(np.std(df_t[c].to_numpy(dtype=float))) > 1e-10
            ]
        else:
            self.selected_thermo_cols_ = []

        sc_names = self._active_sc_names()
        if sc_names:
            mat_s = np.vstack(
                [
                    compute_superconductivity_descriptors(
                        c,
                        include_s1=self.include_s1,
                        include_s2=self.include_s2,
                        include_s3=self.include_s3,
                        include_s4=self.include_s4,
                        o_unspecified=ou,
                    )
                    for c, ou in zip(comps, o_unspec)
                ]
            )
            df_s = pd.DataFrame(mat_s, columns=sc_names)
            self.selected_sc_cols_ = [
                c for c in sc_names if float(np.std(df_s[c].to_numpy(dtype=float))) > 1e-10
            ]
        else:
            self.selected_sc_cols_ = []

        if self.include_fractions:
            self.elements_ = sorted({str(el) for c in comps if c is not None for el in c.elements})
        else:
            self.elements_ = []
        return self

    def transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        comps, o_unspec = self._parse_list(formulas)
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

        if self.include_thermo and self.selected_thermo_cols_:
            from simphys.domains.thermodynamics import (
                THERMO_DELTA_FEATURE_NAMES,
                compute_thermo_delta_descriptors,
            )

            mat_t = np.vstack(
                [compute_thermo_delta_descriptors(c, include_t1=True, include_t2=True, include_t3=True) for c in comps]
            )
            df_t = pd.DataFrame(mat_t, columns=THERMO_DELTA_FEATURE_NAMES)
            parts.append(df_t[self.selected_thermo_cols_].reset_index(drop=True))

        sc_names = self._active_sc_names()
        if sc_names and self.selected_sc_cols_:
            mat_s = np.vstack(
                [
                    compute_superconductivity_descriptors(
                        c,
                        include_s1=self.include_s1,
                        include_s2=self.include_s2,
                        include_s3=self.include_s3,
                        include_s4=self.include_s4,
                        o_unspecified=ou,
                    )
                    for c, ou in zip(comps, o_unspec)
                ]
            )
            df_s = pd.DataFrame(mat_s, columns=sc_names)
            parts.append(df_s[self.selected_sc_cols_].reset_index(drop=True))

        if self.include_fractions and self.elements_:
            parts.append(self._encode_fractions(comps))

        if not parts:
            raise RuntimeError("SuperconductivityFeaturizer has no active features; call fit() first.")
        out = pd.concat(parts, axis=1)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def fit_transform(self, formulas: Sequence[str | Composition]) -> pd.DataFrame:
        return self.fit(formulas).transform(formulas)
