"""Grouped POD analysis and plotting for the sweep scripts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tfmsens.pod.stats import analyse


def grouped(a, y, lo, hi, groups) -> dict:
    """Analyse each unique value of `groups` (e.g. noise level) separately."""
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[f"{g:.6g}"] = analyse(a[m], y[m], lo[m], hi[m])
    return out


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def plot_pod(series: dict, path, title: str) -> None:
    """series: label -> analyse() dict. Draws model POD curves and the a90 marker."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, r in series.items():
        ax.semilogx(np.array(r["grid_a"]) * 1e3, r["grid_pod"], label=f"{label}: a90/95 = {r['a90_95']*1e3:.2f} mm")
    ax.axhline(0.9, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("hole diameter a (mm)")
    ax.set_ylabel("POD")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
