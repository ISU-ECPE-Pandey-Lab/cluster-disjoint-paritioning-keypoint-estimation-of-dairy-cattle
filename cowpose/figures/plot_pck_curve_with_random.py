"""Fig. 10: PCKh as a function of the threshold theta, per protocol.

Both backbones are pooled per protocol (n = 6: 2 backbones x 3 seeds); the
line is the mean and the band 1 SD. Reads results/pckh_3seed_results.csv.

Output: figures/output/fig12_pck_curve_with_random.png
"""

import matplotlib

# Agg backend must be set before pyplot is imported.
matplotlib.use("Agg")
from cowpose import paths
from cowpose.paper_colors import SPLIT_COLORS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = paths.RESULTS / "pckh_3seed_results.csv"
OUT = paths.FIGURES / "fig12_pck_curve_with_random.png"

SPLITS = [
    ("random", "Random Split", SPLIT_COLORS["random"]),
    ("cross_session", "Session-Disjoint", SPLIT_COLORS["session"]),
    ("cluster_disjoint", "Cluster-Disjoint", SPLIT_COLORS["cluster"]),
]


def band_for_pooled(df: pd.DataFrame, eval_split: str) -> tuple:
    """Computes the backbone-pooled PCKh band for one split protocol.

    Pools YOLOv8m and YOLO26m into one sample per theta (n = 6, 2 backbones
    x 3 seeds), as the Fig. 9 bars do.

    Args:
        df: DataFrame with columns arch, kp_idx, eval_split, theta, pckh,
            seed.
        eval_split: Evaluation split key, e.g. "random" or "cross_session".

    Returns:
        Tuple of (thetas, mean, std, n_pooled). Returns (None, None, None, 0)
        when no rows are found.
    """
    sub = df[(df["kp_idx"] == -1) & (df["eval_split"] == eval_split)].copy()
    sub["pckh"] = pd.to_numeric(sub["pckh"], errors="coerce")
    sub["arch_seed"] = sub["arch"].astype(str) + "_" + sub["seed"].astype(str)
    piv = sub.pivot_table(
        index="theta", columns="arch_seed", values="pckh", aggfunc="mean"
    )
    piv = piv.sort_index()
    if piv.empty:
        return None, None, None, 0
    thetas = piv.index.values.astype(float)
    arr = piv.values
    mean = np.nanmean(arr, axis=1)
    std = np.nanstd(arr, axis=1, ddof=0)
    # PCKh at theta=0 is 0 by definition (no prediction lands exactly on the
    # ground-truth pixel), and isn't in the exported theta grid, which starts
    # at 0.02. Prepend it so each curve anchors at the true origin.
    thetas = np.concatenate([[0.0], thetas])
    mean = np.concatenate([[0.0], mean])
    std = np.concatenate([[0.0], std])
    return thetas, mean, std, arr.shape[1]


def main() -> None:
    """Reads PCKh results, renders the pooled band plot, and saves PNG."""
    df = pd.read_csv(CSV)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("white")

    for eval_split, label, color in SPLITS:
        thetas, mean, std, n_pooled = band_for_pooled(df, eval_split)
        if thetas is None or n_pooled == 0:
            print(f"[skip] {eval_split}: no rows yet")
            continue
        ax.fill_between(thetas, mean - std, mean + std,
                        color=color, alpha=0.15, label="_nolegend_")
        auc = float(np.trapezoid(mean, thetas) / (thetas[-1] - thetas[0]))
        ax.plot(
            thetas, mean, color=color, lw=2.4, marker="o", markersize=4,
            label=f"{label} (N={n_pooled}, AUC={auc:.3f})",
        )

    ax.set_xlabel("Theta", fontsize=15)
    ax.set_ylabel("PCKh (val)", fontsize=15)
    # Importance is carried by font size, not weight: title > labels > legend.
    ax.set_title("PCKh vs theta by partitioning protocol", fontsize=18)
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(loc="lower right", fontsize=16, framealpha=0.9)

    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
