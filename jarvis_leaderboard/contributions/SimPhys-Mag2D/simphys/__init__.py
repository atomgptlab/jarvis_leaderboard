"""Self-contained SimPhys subset bundled for JARVIS-Leaderboard SimPhys-Mag2D submission."""

from .core import SimPhysRegressor
from .domains import MagnetismFeaturizer

__all__ = ["SimPhysRegressor", "MagnetismFeaturizer"]
