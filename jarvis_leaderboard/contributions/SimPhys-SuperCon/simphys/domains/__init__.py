"""Domain-physics feature plugins bundled for SimPhys-SuperCon."""

from .electronic import ELECTRONIC_FEATURE_NAMES, compute_electronic_descriptors
from .superconductivity import (
    S1_FEATURE_NAMES,
    S2_FEATURE_NAMES,
    S3_FEATURE_NAMES,
    S4_FEATURE_NAMES,
    SUPERCON_DELTA_FEATURE_NAMES,
    SuperconductivityFeaturizer,
    clean_supercon_formula,
    compute_superconductivity_descriptors,
    is_oxygen_unspecified_formula,
    parse_supercon_composition,
)

__all__ = [
    "ELECTRONIC_FEATURE_NAMES",
    "S1_FEATURE_NAMES",
    "S2_FEATURE_NAMES",
    "S3_FEATURE_NAMES",
    "S4_FEATURE_NAMES",
    "SUPERCON_DELTA_FEATURE_NAMES",
    "SuperconductivityFeaturizer",
    "clean_supercon_formula",
    "compute_electronic_descriptors",
    "compute_superconductivity_descriptors",
    "is_oxygen_unspecified_formula",
    "parse_supercon_composition",
]
