"""Convenience re-exports of the quadruple-tank benchmark from ``systems``."""

from .systems import QuadrupleTank as Tank
from .systems import generate, generate_tank_trajectory

__all__ = ["Tank", "generate", "generate_tank_trajectory"]
