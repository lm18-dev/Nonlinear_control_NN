"""Shared Matplotlib styling for consistent figures across notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#C0392B",
    "slate": "#4B5563",
    "purple": "#6D28D9",
    "emerald": "#059669",
}


def set_notebook_style() -> None:
    """Apply clean typography, gridlines, and high-DPI defaults for notebook plots."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9,
            "lines.linewidth": 1.9,
        }
    )
