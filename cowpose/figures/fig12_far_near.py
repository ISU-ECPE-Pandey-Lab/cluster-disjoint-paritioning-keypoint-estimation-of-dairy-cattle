"""Fig. 12: PCKh@0.5 and OKS for far- vs near-side leg keypoints.

Row 0: PCKh@0.5 far vs near
(results/pckh_3seed_results.csv). Row 1: mean OKS far vs near
(results/far_vs_near_oks*.csv, results/per_keypoint/). Columns:
session-disjoint and cluster-disjoint splits. Paired significance tests
are written to results/tables/.

Typical usage example:

    python -m cowpose.figures.fig12_far_near
"""

import csv

import matplotlib

matplotlib.use("Agg")
from cowpose import paths  # pylint: disable=wrong-import-position
from cowpose.paper_colors import \
    MODEL_COLORS  # pylint: disable=wrong-import-position
from cowpose.paper_colors import MODEL_COLORS_LIGHT
from cowpose.paper_stats import \
    format_p  # pylint: disable=wrong-import-position
from cowpose.paper_stats import holm
from cowpose.paper_stats import paired_wilcoxon
from cowpose.paper_stats import sig_stars
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position

# 2x2 grid. Rows: PCKh@0.5, mean OKS. Columns: session-disjoint,
# cluster-disjoint. Each draw_*_panel() draws onto a passed-in axes and
# writes its significance tests to results/tables/.


PCKH_CSV = paths.RESULTS / "pckh_3seed_results.csv"
PCKH_PAIRS = [
    ("ForeFoot",     "FarForeFoot",     "NearForeFoot"),
    ("ForeFetlock",  "FarForeFetlock",  "NearForeFetlock"),
    ("ForeKnee",     "FarForeKnee",     "NearForeKnee"),
    ("HindHoof",     "FarHindHoof",     "NearHindHoof"),
    ("HindFetlock",  "FarHindFetlock",  "NearHindFetlock"),
    ("HindHock",     "FarHindHock",     "NearHindHock"),
]
PCKH_SPLIT_CONFIGS = {
    "cross_session": {
        "split_label": "cross-session",
        "eval_split_key": "cross_session",
        "test_name": "fig6_2_pckh_far_vs_near_tests.csv",
    },
    "cluster_disjoint": {
        "split_label": "cluster-disjoint (DINOv3 K=9)",
        "eval_split_key": "cluster_disjoint",
        "test_name": "fig6_2_pckh_far_vs_near_tests_cluster.csv",
    },
}

OKS_PAIR_ORDER = ["ForeFoot", "ForeFetlock", "ForeKnee", "HindHoof", "HindFetlock", "HindHock"]
OKS_PAIR_KPS = {
    "ForeFoot": ("FarForeFoot", "NearForeFoot"),
    "ForeFetlock": ("FarForeFetlock", "NearForeFetlock"),
    "ForeKnee": ("FarForeKnee", "NearForeKnee"),
    "HindHoof": ("FarHindHoof", "NearHindHoof"),
    "HindFetlock": ("FarHindFetlock", "NearHindFetlock"),
    "HindHock": ("FarHindHock", "NearHindHock"),
}
OKS_ARCH_COL = {"v8": "oks_v8", "v26": "oks_v26"}


def _write_tests(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {path}")


def _pckh_far_near_tests(sub):
    wide = sub.pivot_table(
        index=["kp_name", "seed"], columns="arch", values="pckh").reset_index()

    def vec(kp_names, arch):
        grp = wide[wide["kp_name"].isin(kp_names)].sort_values(["kp_name", "seed"])
        return grp[arch].to_numpy()

    far_kps = [far for _, far, _ in PCKH_PAIRS]
    near_kps = [near for _, _, near in PCKH_PAIRS]

    omni, rows = {}, []
    for arch in ("yolov8m", "yolo26m"):
        res = paired_wilcoxon(vec(near_kps, arch), vec(far_kps, arch))
        omni[arch] = res
        rows.append({
            "contrast": "near_vs_far", "group": arch, "pair": "ALL",
            "n_pairs": res["n_pairs"],
            "median_diff_near_minus_far": f"{res['median_diff']:.6f}",
            "ci_lo": f"{res['ci_lo']:.6f}", "ci_hi": f"{res['ci_hi']:.6f}",
            "wilcoxon_stat": f"{res['statistic']:.4f}",
            "wilcoxon_p": f"{res['p']:.6g}", "seeds_agree_on_sign": "",
        })
    for side, kps in (("far", far_kps), ("near", near_kps)):
        res = paired_wilcoxon(vec(kps, "yolo26m"), vec(kps, "yolov8m"))
        rows.append({
            "contrast": "v8_vs_v26", "group": side, "pair": "ALL",
            "n_pairs": res["n_pairs"],
            "median_diff_near_minus_far": f"{res['median_diff']:.6f}",
            "ci_lo": f"{res['ci_lo']:.6f}", "ci_hi": f"{res['ci_hi']:.6f}",
            "wilcoxon_stat": f"{res['statistic']:.4f}",
            "wilcoxon_p": f"{res['p']:.6g}", "seeds_agree_on_sign": "",
        })
    for display, far_kp, near_kp in PCKH_PAIRS:
        for arch in ("yolov8m", "yolo26m"):
            g = wide[wide["kp_name"].isin([far_kp, near_kp])]
            n = g[g["kp_name"] == near_kp].sort_values("seed")[arch].to_numpy()
            f = g[g["kp_name"] == far_kp].sort_values("seed")[arch].to_numpy()
            deltas = n - f
            signs = {np.sign(d) for d in deltas if d != 0}
            rows.append({
                "contrast": "near_vs_far", "group": arch, "pair": display,
                "n_pairs": int(len(deltas)),
                "median_diff_near_minus_far": f"{float(np.mean(deltas)):.6f}",
                "ci_lo": "", "ci_hi": "", "wilcoxon_stat": "", "wilcoxon_p": "",
                "seeds_agree_on_sign": len(signs) == 1,
            })
    return omni, rows


def draw_pckh_panel(ax, split):
    cfg = PCKH_SPLIT_CONFIGS[split]
    df = pd.read_csv(PCKH_CSV)
    df["pckh"] = pd.to_numeric(df["pckh"], errors="coerce")
    sub = df[
        (df["theta"] == 0.5) &
        (df["eval_split"] == cfg["eval_split_key"]) &
        (df["kp_idx"] >= 0)
    ].copy()
    if sub.empty:
        raise SystemExit(f"no rows for eval_split={cfg['eval_split_key']} in {PCKH_CSV}")

    omni, test_rows = _pckh_far_near_tests(sub)
    for arch, res in omni.items():
        print(f"  [{split}] {arch} near-vs-far omnibus (n={res['n_pairs']}): "
              f"median {res['median_diff']:+.4f}  {format_p(res['p'])}")
    _write_tests(paths.TABLES / cfg["test_name"], test_rows)

    def get_stats(arch, kp_name):
        rows = sub[(sub["arch"] == arch) & (sub["kp_name"] == kp_name)]
        vals = rows["pckh"].dropna().values
        if len(vals) == 0:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0

    pair_labels = [p[0] for p in PCKH_PAIRS]
    x = np.arange(len(PCKH_PAIRS))
    width = 0.20
    bars_spec = [
        ("yolov8m", "near", MODEL_COLORS["v8"],        "YOLOv8m-pose (near)"),
        ("yolov8m", "far",  MODEL_COLORS_LIGHT["v8"],  "YOLOv8m-pose (far)"),
        ("yolo26m", "near", MODEL_COLORS["v26"],        "YOLO26m-pose (near)"),
        ("yolo26m", "far",  MODEL_COLORS_LIGHT["v26"],  "YOLO26m-pose (far)"),
    ]
    for i, (arch, side, color, label) in enumerate(bars_spec):
        vals, errs = [], []
        for _, far_kp, near_kp in PCKH_PAIRS:
            kp_name = far_kp if side == "far" else near_kp
            m, s = get_stats(arch, kp_name)
            vals.append(m)
            errs.append(s)
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width=width, color=color, label=label,
               edgecolor="black", linewidth=0.5,
               yerr=errs, error_kw=dict(ecolor="black", capsize=2.5, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=19)
    ax.set_ylabel("PCKh@0.5", fontsize=19)
    ax.set_title(
        "Session-Disjoint split" if split == "cross_session"
        else "Cluster-Disjoint split",
        fontsize=21,
    )
    ax.set_ylim(0.6, 0.95)
    ax.tick_params(axis="y", labelsize=17)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def _oks_far_near_tests(raw_path):
    raw = pd.read_csv(raw_path)
    sub = raw[raw["vis_label"] == "visible"]
    cell = sub.groupby(["kp_name", "session", "seed"])[
        ["oks_v26", "oks_v8"]].mean().reset_index()

    def series(kp_name, col):
        grp = cell[cell["kp_name"] == kp_name].sort_values(["session", "seed"])
        return grp[col].to_numpy()

    families = {"near_vs_far": [], "v8_vs_v26": []}
    raw_rows = []
    for pair in OKS_PAIR_ORDER:
        far_kp, near_kp = OKS_PAIR_KPS[pair]
        for model, col in OKS_ARCH_COL.items():
            far_v = series(far_kp, col)
            near_v = series(near_kp, col)
            res = paired_wilcoxon(near_v, far_v)
            families["near_vs_far"].append(((pair, model), res))
            raw_rows.append({"pair": pair, "contrast": "near_vs_far", "group": model, "res": res})
        for side, kp_name in (("far", far_kp), ("near", near_kp)):
            v26_v = series(kp_name, "oks_v26")
            v8_v = series(kp_name, "oks_v8")
            res = paired_wilcoxon(v26_v, v8_v)
            families["v8_vs_v26"].append(((pair, side), res))
            raw_rows.append({"pair": pair, "contrast": "v8_vs_v26", "group": side, "res": res})

    holm_p = {}
    for fam in families.values():
        adj = holm([r["p"] for _, r in fam])
        for (key, _), p_adj in zip(fam, adj):
            holm_p[key] = p_adj

    stars, rows = {}, []
    for rr in raw_rows:
        res = rr["res"]
        p_holm = holm_p[(rr["pair"], rr["group"])]
        if rr["contrast"] == "near_vs_far":
            stars[(rr["pair"], rr["group"])] = sig_stars(p_holm)
        rows.append({
            "pair": rr["pair"], "contrast": rr["contrast"], "group": rr["group"],
            "n_pairs": res["n_pairs"],
            "median_diff": f"{res['median_diff']:.6f}",
            "ci_lo": f"{res['ci_lo']:.6f}", "ci_hi": f"{res['ci_hi']:.6f}",
            "wilcoxon_stat": f"{res['statistic']:.4f}",
            "wilcoxon_p": f"{res['p']:.6g}",
            "wilcoxon_p_holm": f"{p_holm:.6g}",
        })
    return rows, stars


def draw_oks_panel(ax, in_path, raw_path, title, ylim, test_name):
    df = pd.read_csv(in_path)
    vis = df[df["vis_label"] == "visible"].copy()
    has_std = "std_oks_v8" in vis.columns and "std_oks_v26" in vis.columns

    test_rows, _ = _oks_far_near_tests(raw_path)
    _write_tests(paths.TABLES / test_name, test_rows)

    table = {}
    for pair in OKS_PAIR_ORDER:
        row = {}
        for side in ("near", "far"):
            s = vis[(vis["kp_pair"] == pair) & (vis["side"] == side)]
            row[("v8", side, "mean")] = float(s["mean_oks_v8"].iloc[0])
            row[("v26", side, "mean")] = float(s["mean_oks_v26"].iloc[0])
            row[("v8", side, "std")] = float(s["std_oks_v8"].iloc[0]) if has_std else 0.0
            row[("v26", side, "std")] = float(s["std_oks_v26"].iloc[0]) if has_std else 0.0
        table[pair] = row

    x = np.arange(len(OKS_PAIR_ORDER))
    width = 0.20
    bars = [
        ("v8",  "near", MODEL_COLORS["v8"],        "YOLOv8m-pose (near)"),
        ("v8",  "far",  MODEL_COLORS_LIGHT["v8"],  "YOLOv8m-pose (far)"),
        ("v26", "near", MODEL_COLORS["v26"],       "YOLO26m-pose (near)"),
        ("v26", "far",  MODEL_COLORS_LIGHT["v26"], "YOLO26m-pose (far)"),
    ]
    for i, (model, side, color, label) in enumerate(bars):
        vals = [table[p][(model, side, "mean")] for p in OKS_PAIR_ORDER]
        errs = [table[p][(model, side, "std")] for p in OKS_PAIR_ORDER]
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width=width, color=color, label=label,
               edgecolor="black", linewidth=0.5,
               yerr=errs if has_std else None,
               error_kw=dict(ecolor="black", capsize=2.5, lw=0.8))

    ymin, ymax = ylim

    ax.set_xticks(x)
    ax.set_xticklabels(OKS_PAIR_ORDER, fontsize=17)
    ax.set_ylabel("Mean OKS (visible keypoints)", fontsize=17)
    ax.set_title(title, fontsize=19)
    ax.set_ylim(ymin, ymax)
    ax.tick_params(axis="y", labelsize=17)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def main():
    """Renders the figure to figures/output/fig12_far_near.png."""
    fig, axes = plt.subplots(2, 2, figsize=(20, 10))
    fig.patch.set_facecolor("white")

    draw_pckh_panel(axes[0, 0], split="cross_session")
    draw_pckh_panel(axes[0, 1], split="cluster_disjoint")
    draw_oks_panel(
        axes[1, 0],
        in_path=paths.RESULTS / "far_vs_near_oks.csv",
        raw_path=paths.RESULTS / "per_keypoint"
                 / "crosssession_3seed" / "per_keypoint_oks.csv",
        title="Session-Disjoint split",
        ylim=(0.60, 0.95),
        test_name="fig6_far_vs_near_oks_tests.csv",
    )
    draw_oks_panel(
        axes[1, 1],
        in_path=paths.RESULTS / "far_vs_near_oks_cluster.csv",
        raw_path=paths.RESULTS / "per_keypoint"
                 / "clusterdisjoint_3seed" / "per_keypoint_oks.csv",
        title="Cluster-Disjoint split",
        ylim=(0.60, 0.95),
        test_name="fig6_far_vs_near_oks_tests_cluster.csv",
    )

    fig.suptitle(
        "PCKh@0.5 and OKS for far vs near-side keypoints on cows' legs",
        fontsize=24,
    )
    # Single shared legend (all four panels use the same four bar labels) placed
    # horizontally below the grid instead of one per panel.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=17,
               bbox_to_anchor=(0.5, 0.0), frameon=True)
    out_path = paths.FIGURES / "fig12_far_near.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
