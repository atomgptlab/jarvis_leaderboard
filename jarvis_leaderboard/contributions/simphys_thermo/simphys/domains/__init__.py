"""Minimal domain physics plugins required by SimPhys-Thermo (electronic + thermodynamics)."""

from .electronic import (
    ELECTRONIC_FEATURE_NAMES,
    InorganicElectronicFeaturizer,
    compute_electronic_descriptors,
)
from .thermodynamics import (
    T1_FEATURE_NAMES,
    T2_FEATURE_NAMES,
    T3_FEATURE_NAMES,
    THERMO_DELTA_FEATURE_NAMES,
    ThermodynamicsFeaturizer,
    compute_thermo_delta_descriptors,
)

__all__ = [
    "ELECTRONIC_FEATURE_NAMES",
    "InorganicElectronicFeaturizer",
    "T1_FEATURE_NAMES",
    "T2_FEATURE_NAMES",
    "T3_FEATURE_NAMES",
    "THERMO_DELTA_FEATURE_NAMES",
    "ThermodynamicsFeaturizer",
    "compute_electronic_descriptors",
    "compute_thermo_delta_descriptors",
]
