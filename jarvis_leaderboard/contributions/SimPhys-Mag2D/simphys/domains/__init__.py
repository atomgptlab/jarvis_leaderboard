"""Domain-physics feature plugins bundled for SimPhys-Mag2D."""

from .electronic import ELECTRONIC_FEATURE_NAMES, compute_electronic_descriptors
from .magnetism import (
    M1_FEATURE_NAMES,
    M2_FEATURE_NAMES,
    M3_FEATURE_NAMES,
    M4_FEATURE_NAMES,
    MAGNETISM_FEATURE_NAMES,
    MagnetismFeaturizer,
    compute_magnetism_descriptors,
    extract_primary_tm_substituent,
)

__all__ = [
    "ELECTRONIC_FEATURE_NAMES",
    "M1_FEATURE_NAMES",
    "M2_FEATURE_NAMES",
    "M3_FEATURE_NAMES",
    "M4_FEATURE_NAMES",
    "MAGNETISM_FEATURE_NAMES",
    "MagnetismFeaturizer",
    "compute_electronic_descriptors",
    "compute_magnetism_descriptors",
    "extract_primary_tm_substituent",
]
