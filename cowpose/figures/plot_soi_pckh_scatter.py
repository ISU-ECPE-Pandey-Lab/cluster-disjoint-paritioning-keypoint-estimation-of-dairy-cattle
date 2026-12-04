"""Fig. 13: external-test PCKh@0.5 over the SOI input plane.

Each external-test video is a point at its fraction of occluded keypoints
(occ, x-axis) and its mean nearest-neighbor cosine similarity to the
training/validation pool (sim, y-axis). Both are independent inputs; the
dependent variable, per-video PCKh@0.5, is encoded as point color. Marker
shape marks the incumbent IVD (farm) / OVD (internet) label, and the dashed
line is the SOI boundary alpha*sim + (1-alpha)*occ = tau.

Inputs are the per-video table from build_external_similarity_occlusion_table
and the per-source PCKh table from eval_pckh_per_source (seed- and
backbone-averaged). The regime selects which training protocol's models
supply the PCKh values (default: cluster-disjoint).

Output:
  figures/output/fig_sim4_soi_pckh.png
  figures/output/data/fig_sim4_soi_pckh.csv

Typical usage example:

    python -m cowpose.figures.plot_soi_pckh_scatter --regime cluster
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")

from cowpose import paper_style  # noqa: F401  pylint: disable=unused-import
from cowpose import paths
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

FIG_DIR = paths.FIGURES
DATA_DIR = FIG_DIR / "data"
PER_VIDEO_CSV = paths.TABLES / "external_similarity_occlusion_per_video.csv"
PCKH_CSV = paths.RESULTS / "external_test_pckh_per_source.csv"
SPLIT_YAML = paths.RESULTS / "external_test_similarity_split.yaml"
STEM = "fig_sim4_soi_pckh"
MARKERS = {"farm": ("o", "IVD"), "internet": ("^", "OVD")}


def build_table(regime: str) -> pd.DataFrame:
    """Joins per-video sim/occ with per-source PCKh@0.5 for one regime."""
    video = pd.read_csv(PER_VIDEO_CSV)
    pckh = pd.read_csv(PCKH_CSV)
    pckh = pckh.rename(columns={f"pckh05_{regime}": "pckh05"})
    pckh = pckh[["source", "pckh05"]].dropna()
    table = video.merge(pckh, left_on="source_short", right_on="source",
                        suffixes=("", "_pckh"))
    table["occ"] = table["occlusion_percent"] / 100.0
    return table[["source_short", "current_label", "n_frames", "occ",
                  "mean_nn_cosine", "soi", "pckh05"]]


def plot(table: pd.DataFrame, alpha: float, tau: float, regime: str) -> None:
    """Draws the occ-sim plane colored by PCKh@0.5 with the SOI boundary."""
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    vmin, vmax = table["pckh05"].min(), table["pckh05"].max()
    points = None
    for label, (marker, display) in MARKERS.items():
        sub = table[table["current_label"] == label]
        points = ax.scatter(
            sub["occ"], sub["mean_nn_cosine"], c=sub["pckh05"], cmap="viridis",
            vmin=vmin, vmax=vmax, marker=marker, s=70, edgecolors="0.2",
            linewidths=0.5, label=f"{display} (n={len(sub)})")
    xlim = ax.get_xlim()
    xs = np.array(xlim)
    ax.plot(xs, (tau - (1 - alpha) * xs) / alpha, color="0.3", lw=1.2,
            ls="--", label=r"SOI = $\tau$")
    ax.set_xlim(xlim)
    ax.set_xlabel("Fraction of occluded keypoints (occ)", fontsize=14)
    ax.set_ylabel("Nearest-neighbor cosine similarity (sim)", fontsize=14)
    ax.set_title("External-test PCKh@0.5 over SOI inputs", fontsize=16)
    ax.grid(alpha=0.3)
    handles = [plt.Line2D([], [], marker=m, ls="", color="0.6",
                          markeredgecolor="0.2", markersize=9,
                          label=f"{d} (n={(table['current_label'] == k).sum()})")
               for k, (m, d) in MARKERS.items()]
    handles.append(ax.lines[0])
    ax.legend(handles=handles, fontsize=12, loc="lower right")
    fig.colorbar(points, ax=ax).set_label("PCKh@0.5", fontsize=14)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{STEM}.png", dpi=600, facecolor="white",
                bbox_inches="tight")
    plt.close(fig)
    table.to_csv(DATA_DIR / f"{STEM}.csv", index=False)
    print(f"wrote {FIG_DIR / (STEM + '.png')} (regime={regime})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regime", default="cluster",
                        choices=["random", "session", "cluster"])
    args = parser.parse_args()
    split = yaml.safe_load(SPLIT_YAML.read_text())
    table = build_table(args.regime)
    plot(table, split["alpha"], split["tau"], args.regime)


if __name__ == "__main__":
    main()
