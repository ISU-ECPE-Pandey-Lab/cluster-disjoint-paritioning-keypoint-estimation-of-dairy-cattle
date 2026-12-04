"""Vertical 1D SOI strip plot for the external test videos.

SOI on the y-axis, one marker per external test video, the tau threshold
as a horizontal line, and the IVD/OVD legend below. Reads the per-video
table and the split definition (alpha, tau) written by
derive_similarity_split_thresholds.

Output:
  figures/output/fig_soi_vertical.png

Typical usage example:

    python -m cowpose.figures.plot_soi_vertical
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from cowpose import paper_style  # noqa: F401  pylint: disable=unused-import
from cowpose import paths
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PER_VIDEO_CSV = paths.TABLES / "external_similarity_occlusion_per_video.csv"
SPLIT_YAML = paths.RESULTS / "external_test_similarity_split.yaml"
FIG_DIR = paths.FIGURES
STEM = "fig_soi_vertical"

TITLE_FONTSIZE = 18
AXIS_LABEL_FONTSIZE = 16
TICK_FONTSIZE = 14
GROUPS = [("farm", "IVD", "#0072B2"), ("internet", "OVD", "#D55E00")]
JITTER_SEED = 0
JITTER_HEIGHT = 0.15

# Axes size in inches; margins below are added around it.
AX_W = 1.49
AX_H = 6.5
MARGIN_LEFT = 0.95   # Room for the SOI label and tick labels.
MARGIN_RIGHT = 0.15
MARGIN_BOTTOM = 0.3
MARGIN_TOP = 0.5


def plot_vertical(table: pd.DataFrame, tau: float) -> None:
    """Draws the vertical SOI strip and saves it.

    Args:
        table: Per-video table with soi and current_label columns.
        tau: SOI threshold separating IVD from OVD.
    """
    # Sorted so the seeded jitter is assigned in a fixed order.
    table = table.sort_values("soi").reset_index(drop=True)
    rng = np.random.default_rng(JITTER_SEED)
    jitter = rng.uniform(-JITTER_HEIGHT, JITTER_HEIGHT, size=len(table))

    fig_w = MARGIN_LEFT + AX_W + MARGIN_RIGHT
    fig_h = MARGIN_BOTTOM + AX_H + MARGIN_TOP
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([MARGIN_LEFT / fig_w, MARGIN_BOTTOM / fig_h,
                       AX_W / fig_w, AX_H / fig_h])
    for label, display, color in GROUPS:
        mask = (table["current_label"] == label).to_numpy()
        ax.scatter(jitter[mask], table.loc[mask, "soi"], s=48, color=color,
                   alpha=0.8, edgecolors="none",
                   label=f"{display} (n={int(mask.sum())})")
    ax.axhline(tau, color="0.3", lw=1.2, ls="--")
    ax.text(-0.48, tau + 0.005, f"tau = {tau:.3f}", ha="left", va="bottom",
            fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("SOI", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_title("Unseen-test videos by Similarity Occlusion Index (SOI)",
                 fontsize=TITLE_FONTSIZE)
    ax.grid(alpha=0.3, axis="y")
    ax.tick_params(labelsize=TICK_FONTSIZE)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=AXIS_LABEL_FONTSIZE,
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.02),
               bbox_transform=ax.transAxes, borderaxespad=0)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"{STEM}.png"
    fig.savefig(out_png, dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


def main() -> None:
    if not PER_VIDEO_CSV.exists() or not SPLIT_YAML.exists():
        raise FileNotFoundError(
            "run cowpose.eval.build_external_similarity_occlusion_table and "
            "cowpose.eval.derive_similarity_split_thresholds first"
        )
    table = pd.read_csv(PER_VIDEO_CSV)
    plot_vertical(table, tau=yaml.safe_load(SPLIT_YAML.read_text())["tau"])


if __name__ == "__main__":
    main()
