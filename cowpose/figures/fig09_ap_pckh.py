"""Fig. 9: AP@0.5 and PCKh@0.5 per partitioning protocol and evaluation set.

Row 0 is pose AP@0.5: validation from each run's Ultralytics log
(results/training_runs/<run>/results.csv), Test set 1 (IVD) and Test set 2
(OVD) from results/external_test_three_regimes_{similar,dissimilar}.csv.
Row 1 is PCKh@0.5: validation from results/pckh_3seed_results.csv, the test
sets pooled from the per-source CSVs written by eval_pckh_per_source.
Bars are means over 6 runs (2 backbones x 3 seeds) with a 1 SD error bar;
markers are the individual runs.

Typical usage example:

    python -m cowpose.figures.fig09_ap_pckh
"""

import matplotlib

matplotlib.use("Agg")
from cowpose import paths  # pylint: disable=wrong-import-position
from cowpose.paper_colors import \
    SPLIT_COLORS  # pylint: disable=wrong-import-position
import matplotlib.lines as mlines  # pylint: disable=wrong-import-position
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position
import yaml  # pylint: disable=wrong-import-position

SPLITS = ["random", "cross_session", "cluster_disjoint"]
SPLIT_LABELS = {"random": "Random Split", "cross_session": "Session-Disjoint",
                "cluster_disjoint": "Cluster-Disjoint"}
COLORS = {"random": SPLIT_COLORS["random"],
          "cross_session": SPLIT_COLORS["session"],
          "cluster_disjoint": SPLIT_COLORS["cluster"]}
MODEL_LABELS = {"yolov8m": "YOLOv8m", "yolo26m": "YOLO26m"}
MARKERS = {"yolov8m": "o", "yolo26m": "x"}
# Regime names used by the external-test CSVs.
REGIME_TO_SPLIT = {"random": "random", "session": "cross_session",
                   "cluster": "cluster_disjoint"}
SCOPES = ["val", "ivd", "ovd"]
SCOPE_LABELS = {"val": "Validation", "ivd": "Test set 1 (IVD)",
                "ovd": "Test set 2 (OVD)"}
FONTSIZE = 14
YLIM_BOTTOM = 0.55


def val_pose_ap50(run):
    """Returns the best validation pose AP@0.5 from a run's training log.

    Ultralytics' first mAP50 column is the box metric; the pose metric is
    the column 'metrics/mAP50(P)'.
    """
    df = pd.read_csv(paths.RESULTS / "training_runs" / run / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return float(df["metrics/mAP50(P)"].max())


def ap_groups():
    """Returns {scope: {(arch, split): per-seed pose AP@0.5}}."""
    val = {}
    for run, (arch, split, _) in paths.PAPER_RUNS.items():
        val.setdefault((arch, split), []).append(val_pose_ap50(run))
    groups = {"val": val}
    for scope, domain in (("ivd", "similar"), ("ovd", "dissimilar")):
        df = pd.read_csv(
            paths.RESULTS / f"external_test_three_regimes_{domain}.csv")
        groups[scope] = {}
        for _, row in df[df["scope"] == "pooled"].iterrows():
            key = (row["backbone"].lower(), REGIME_TO_SPLIT[row["regime"]])
            groups[scope].setdefault(key, []).append(float(row["pose_map50"]))
    return groups


def pooled_external_pckh(sources):
    """Pools per-seed PCKh@0.5 over the given external test videos.

    For each (backbone, regime, seed), sums hits (round(pckh * n)) and n over
    the videos, skipping videos with n == 0 (their pckh is NaN).

    Args:
        sources: Set of source names (without the "p9::" prefix).

    Returns:
        {(arch, split): list of per-seed PCKh@0.5}.
    """
    groups = {}
    for arch, suffix in (("yolo26m", ""), ("yolov8m", "_yolov8")):
        df = pd.read_csv(paths.RESULTS /
                         f"external_test_pckh_per_source_perseed{suffix}.csv")
        sub = df[(df["theta"] == 0.5) & (df["kp_idx"] == -1)
                 & df["source"].isin(sources)]
        for (regime, _), rows in sub.groupby(["regime", "seed"]):
            valid = rows[rows["n"] > 0]
            hits = float(np.round(valid["pckh"].values
                                  * valid["n"].values).sum())
            n = float(valid["n"].values.sum())
            groups.setdefault((arch, REGIME_TO_SPLIT[regime]), []).append(
                hits / n)
    return groups


def pckh_groups():
    """Returns {scope: {(arch, split): per-seed PCKh@0.5}}."""
    df = pd.read_csv(paths.RESULTS / "pckh_3seed_results.csv")
    df["pckh"] = pd.to_numeric(df["pckh"], errors="coerce")
    df = df[(df["theta"] == 0.5) & (df["kp_idx"] == -1)]
    val = {(arch, split): df[(df["arch"] == arch)
                             & (df["eval_split"] == split)]["pckh"]
           .dropna().values
           for arch in MODEL_LABELS for split in SPLITS}

    # IVD/OVD membership from the SOI threshold (derive_similarity_split_
    # thresholds). Source names there carry "p9::" and "OTHER::" prefixes.
    with open(paths.RESULTS / "external_test_similarity_split.yaml",
              encoding="utf-8") as f:
        domains = yaml.safe_load(f)

    def bare(names):
        return {s.removeprefix("p9::").removeprefix("OTHER::") for s in names}

    return {"val": val,
            "ivd": pooled_external_pckh(bare(domains["similar"])),
            "ovd": pooled_external_pckh(bare(domains["dissimilar"]))}


def draw_panel(ax, groups, models, ylabel):
    """Draws one row: a block of three protocol bars per evaluation set.

    Args:
        ax: Axes to draw on.
        groups: {scope: {(arch, split): per-seed values}}.
        models: Backbone order for the seed markers and the legend.
        ylabel: Y axis label.
    """
    bar_width, within_gap, block_gap = 0.62, 0.775, 0.5
    block_x, start = {}, 0.0
    for scope in SCOPES:
        block_x[scope] = [start + i * within_gap for i in range(len(SPLITS))]
        start = block_x[scope][-1] + within_gap + block_gap

    rng = np.random.default_rng(42)  # Seed-marker jitter.
    bar_top = []
    for scope in SCOPES:
        for x, split in zip(block_x[scope], SPLITS):
            vals = np.concatenate([np.asarray(groups[scope][(m, split)],
                                              dtype=float) for m in models])
            mean_v, std_v = float(np.mean(vals)), float(np.std(vals))
            head = max(mean_v + std_v, float(np.max(vals)))
            bar_top.append(head)
            ax.bar(x, mean_v, width=bar_width, color=COLORS[split],
                   alpha=0.82, edgecolor="#333333", linewidth=0.8, zorder=3)
            ax.errorbar(x, mean_v, yerr=std_v, fmt="none", color="black",
                        capsize=3, linewidth=1.1, zorder=5)
            for m in models:
                mv = np.asarray(groups[scope][(m, split)], dtype=float)
                jitter = rng.uniform(-0.12, 0.12, size=len(mv))
                ax.plot(x + jitter, mv, MARKERS[m], color="black", ms=4.5,
                        zorder=6, alpha=0.9, markeredgewidth=1.2,
                        linestyle="none")
            ax.text(x, head + 0.006, f"{mean_v:.3f}", ha="center",
                    va="bottom", fontsize=FONTSIZE, color="#333333",
                    zorder=7)

    # Y ticks are chosen on this provisional range (headroom above the
    # tallest bar), then frozen before the final 0.55-1.0 limits are set.
    top = max(bar_top) + 0.045
    ax.set_ylim(YLIM_BOTTOM, top + 0.055)
    ax.set_yticks([t for t in ax.get_yticks() if t <= 1.0 + 1e-9])
    ax.set_xlim(block_x[SCOPES[0]][0] - 0.6, block_x[SCOPES[-1]][-1] + 0.6)
    ax.set_xticks([x for scope in SCOPES for x in block_x[scope]])
    ax.set_xticklabels([SPLIT_LABELS[s] for _ in SCOPES for s in SPLITS],
                       fontsize=FONTSIZE, rotation=20, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=FONTSIZE)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Evaluation-set label and underline below each block of bars.
    trans = ax.get_xaxis_transform()
    for scope in SCOPES:
        lo = block_x[scope][0] - bar_width / 2
        hi = block_x[scope][-1] + bar_width / 2
        ax.plot([lo, hi], [-0.20, -0.20], transform=trans, color="black",
                linewidth=1.0, clip_on=False)
        ax.text((lo + hi) / 2, -0.24, SCOPE_LABELS[scope], transform=trans,
                ha="center", va="top", fontsize=FONTSIZE, clip_on=False)

    handles = [mlines.Line2D([], [], color="black", marker=MARKERS[m],
                             linestyle="none", markersize=6,
                             markeredgewidth=1.2, label=MODEL_LABELS[m])
               for m in models]
    ax.legend(handles=handles, loc="lower left", fontsize=FONTSIZE,
              framealpha=0.9)
    ax.set_ylim(YLIM_BOTTOM, 1.0)


def main():
    """Renders the figure to figures/output/fig09_ap_pckh.png."""
    fig, (ax_ap, ax_pckh) = plt.subplots(2, 1, figsize=(10.5, 11.2))
    fig.patch.set_facecolor("white")
    draw_panel(ax_ap, ap_groups(), ["yolo26m", "yolov8m"], "AP@0.5")
    draw_panel(ax_pckh, pckh_groups(), ["yolov8m", "yolo26m"], "PCKh@0.5")
    fig.suptitle("AP@0.5 and PCKh@0.5 for video partitioning protocols",
                 fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, 0.99), h_pad=3.0)
    out_path = paths.FIGURES / "fig09_ap_pckh.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
