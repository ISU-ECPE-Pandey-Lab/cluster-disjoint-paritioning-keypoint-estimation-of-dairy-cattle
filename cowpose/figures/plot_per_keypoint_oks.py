"""
Figure 2: Per-keypoint OKS by visibility stratum (visible vs occluded),
combined across both split protocols into one 2x2 grid.
Output: figures/output/fig2_per_keypoint_oks.png

Rows are the split protocol (Session-Disjoint, Cluster-Disjoint); columns are
the visibility stratum (visible, occluded).
"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from cowpose import paths
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO = str(paths.ROOT)
OUT_PATH = os.path.join(paths.FIGURES, "fig2_per_keypoint_oks.png")

SPLIT_CONFIGS = {
    "cross_session": {
        "csv": "results/per_keypoint/crosssession_3seed/per_keypoint_summary.csv",
        "split_label": "Session-Disjoint",
        "row_label": "Session-Disjoint Split",
    },
    "cluster_disjoint": {
        "csv": "results/per_keypoint/clusterdisjoint_3seed/per_keypoint_summary.csv",
        "split_label": "Cluster-Disjoint (DINOv3 K=9)",
        "row_label": "Cluster-Disjoint Split",
    },
}

# Anatomical group -> list of kp_idx in display order (top to bottom on chart)
# Far/Near halves of each limb get separate divider lines but share one
# legend swatch; the y-tick label text itself spells out "Far"/"Near".
GROUPS = {
    "Head": [0, 1],
    "Far Fore Limb": [2, 3, 4],
    "Near Fore Limb": [5, 6, 7],
    "Back": [8, 9, 10, 11],
    "Far Hind Limb": [12, 13, 14],
    "Near Hind Limb": [15, 16, 17],
    "Pelvis": [18, 19],
}
# 5-color palette validated with scripts/validate_palette.js (dataviz skill):
# all pairs pass the normal-vision floor (delta E >= 15) and chroma floor.
STRUCTURAL_COLORS = {
    "Head": "#8e44ad",
    "Fore Limb": "#2e8b57",
    "Back": "#b8860b",
    "Hind Limb": "#c2185b",
    "Pelvis": "#006c94",
}
# YOLOv8 bars are hatched (dashed look), YOLO26 bars are solid.
V8_HATCH = "\\\\\\"
BAR_HEIGHT = 0.36
matplotlib.rcParams['hatch.linewidth'] = 1.5

def build_order():
    order = []
    for group, idxs in GROUPS.items():
        for idx in idxs:
            order.append((idx, group))
    return order  # list of (kp_idx, group)


def structural_color(group):
    """Maps a GROUPS name to its STRUCTURAL_COLORS entry (Far/Near merged)."""
    return STRUCTURAL_COLORS[group.replace("Far ", "").replace("Near ", "")]


def plot_panel(ax, df, order, y_pos, vis_label):
    """Draws one visible/occluded panel of paired bars onto ax."""
    sub = df[df["vis_label"] == vis_label].copy()
    sub = sub.set_index("kp_idx")

    for kp_idx, group in order:
        y = y_pos[kp_idx]
        color = structural_color(group)
        row = sub.loc[kp_idx] if kp_idx in sub.index else None
        if row is None:
            continue
        v8_val = float(row["mean_oks_v8"])
        v26_val = float(row["mean_oks_v26"])
        v8_std = float(row.get("std_oks_v8", 0.0))
        v26_std = float(row.get("std_oks_v26", 0.0))

        # Draw bars side-by-side with horizontal error bars from 3-seed std
        ax.barh(y + BAR_HEIGHT / 2, v8_val, height=BAR_HEIGHT - 0.03,
                color=color, alpha=0.4, edgecolor="black", linewidth=0.5,
                hatch=V8_HATCH, xerr=v8_std,
                error_kw=dict(ecolor="black", capsize=1.5, lw=0.5))
        ax.barh(y - BAR_HEIGHT / 2, v26_val, height=BAR_HEIGHT - 0.03,
                color=color, alpha=1, edgecolor="black", linewidth=0.5,
                xerr=v26_std, error_kw=dict(ecolor="black", capsize=1.5, lw=0.5))

    ax.xaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(0.4, 1.00)
    ax.tick_params(axis="x", labelsize=10)


def main():
    order = build_order()
    # y positions: bottom to top so anatomical head is at top
    n = len(order)
    y_pos = {kp_idx: n - 1 - i for i, (kp_idx, _) in enumerate(order)}

    fig, axes = plt.subplots(2, 2, figsize=(7.48, 9.0), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    col_titles = ["Visible keypoints", "Occluded keypoints"]
    kp_names = None

    for row_i, cfg in enumerate(SPLIT_CONFIGS.values()):
        csv_path = os.path.join(REPO, cfg["csv"])
        df = pd.read_csv(csv_path)
        if kp_names is None:
            kp_names = {row["kp_idx"]: row["kp_name"]
                        for _, row in df.iterrows()}

        for col_i, vis_label in enumerate(["visible", "occluded"]):
            ax = axes[row_i][col_i]
            plot_panel(ax, df, order, y_pos, vis_label)
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=14, pad=6)
            if row_i == len(SPLIT_CONFIGS) - 1:
                ax.set_xlabel("Mean OKS", fontsize=12)

        # Group dividers, on both columns of this row.
        for col_i in range(2):
            ax = axes[row_i][col_i]
            prev_group = None
            for kp_idx, group in reversed(order):
                y = y_pos[kp_idx]
                if prev_group is not None and group != prev_group:
                    ax.axhline(y - 0.5, color="#cccccc", lw=0.8, zorder=1)
                prev_group = group

        # Row label + y-tick keypoint labels, left column only.
        ax0 = axes[row_i][0]
        ytick_pos = [y_pos[kp_idx] for kp_idx, _ in order]
        ytick_labels = [kp_names.get(kp_idx, str(kp_idx)) for kp_idx, _ in order]
        ax0.set_yticks(ytick_pos)
        ax0.set_yticklabels(ytick_labels, fontsize=10, color="black")
        ax0.set_ylabel(cfg["row_label"], fontsize=12, labelpad=8)
        axes[row_i][1].tick_params(labelleft=False)

    # Legends live below the grid (figure-level), never inside plot area,
    # since horizontal bars start at x=0 and there is no in-axes corner
    # guaranteed free of data across any of the four panels.
    legend_patches = [
        mpatches.Patch(facecolor="white", edgecolor="black", hatch=V8_HATCH,
                       label="YOLOv8m-pose"),
        mpatches.Patch(facecolor="white", edgecolor="black",
                       label="YOLO26m-pose"),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               bbox_to_anchor=(0.5, 0.036), ncol=len(legend_patches),
               fontsize=10, framealpha=0.95, title="Model",
               title_fontsize=10)

    group_patches = [
        mpatches.Patch(color=c, label=g) for g, c in STRUCTURAL_COLORS.items()
    ]
    fig.legend(handles=group_patches, loc="lower center",
               bbox_to_anchor=(0.5, -0.020), ncol=len(group_patches),
               fontsize=10, framealpha=0.95, title="Anatomical group",
               title_fontsize=10)

    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.155, top=0.97,
                        hspace=0.09, wspace=0.05)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=600, facecolor="white", bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
