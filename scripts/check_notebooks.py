"""Headless validation runner: executes every notebook cell in a clean namespace."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import traceback
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")

import matplotlib.pyplot as plt
import nbformat
import torch

torch.set_num_threads(1)
root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root))

for path in sorted((root / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    namespace = {"__name__": "__main__"}
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        try:
            exec(compile(cell.source, f"{path.name}:cell{idx}", "exec"), namespace)
            plt.close("all")
        except Exception:
            print(f"FAILED {path.name}, cell {idx}")
            traceback.print_exc()
            raise SystemExit(1)
    print(f"PASS {path.name}")
