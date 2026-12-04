"""Findings figure for the per-frame split-similarity analysis.

Builds a figure off the DINOv3 per-frame nearest-neighbor cosine that
compute_frame_split_nn_similarity.py already computes, focused on the
held-out-facing direction (each val frame -> its nearest train frame):

  fig_split_similarity_headline.png
      One bar per protocol: mean val-to-nearest-train cosine. This is the
      "mean similarity between partitions" bar chart.

The embedding loader, L2 normalization, protocol-label logic and the chunked
nearest_max_cosine are imported from the eval module so nothing is
re-implemented.

Typical usage example:

    python -m cowpose.figures.plot_split_similarity_findings
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from cowpose import paths
from cowpose.eval import compute_frame_split_nn_similarity as nn
from cowpose.paper_colors import SPLIT_COLORS
from cowpose.paper_stats import holm
from cowpose.paper_stats import mann_whitney
from cowpose.paper_stats import sig_label
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = paths.FIGURES
SIDECAR = OUT_DIR / "data/fig_split_similarity_findings.csv"
STATS_SIDECAR = OUT_DIR / "data/fig_split_similarity_stats.csv"
TITLE_FS = 24

# Aggregation units for the pairwise significance test in the stats sidecar.
# Consecutive video frames are near duplicates, so a frame-level test has an
# effective n far below its nominal one and returns p = 0 for every contrast
# whatever the data say. The test therefore runs on per-unit mean cosines.
# source_key is the coarsest independent recording; session is carried
# alongside it so the stats sidecar shows the verdict does not hinge on it.
AGG_UNITS = ("source_key", "session")

# The headline panel is sized to the t-SNE panels (figsize (9, 8) in
# render_frame_tsne.py) so the two figure families have the same
# proportions on the page. Those save with tight_layout but no tight bbox,
# so the saved PNG is exactly figsize * dpi; the headline matches that or
# the crop would pull it off ratio. Only the shape is shared, not the dpi.
TSNE_FIGSIZE = (9, 8)

# Type scale for the headline panel only. Sized for the taller t-SNE-shaped
# canvas, where the old 12/13 pt axis text read as tiny.
HEADLINE_LABEL_FS = 22
HEADLINE_TICK_FS = 22
HEADLINE_VALUE_FS = 22
HEADLINE_TITLE_FS = TITLE_FS + 2

Y_LABEL = "Mean cosine similarity of nearest train/val pair"


def collect(
    chunk: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Returns per-frame and per-unit nearest-train cosines per protocol.

    Args:
        chunk: Query block size for nn.nearest_max_cosine.

    Returns:
        Tuple (per_frame, per_unit). per_frame maps protocol display label ->
        float32 array of one cosine per validation frame (its max over the
        training partition); this is what the three figures plot. per_unit
        maps each name in AGG_UNITS -> the same protocol labels -> one mean
        cosine per validation unit, which is what the bracket test consumes.
    """
    emb_int, frame_index, _ = nn.load_matrices()
    per_frame: dict[str, np.ndarray] = {}
    per_unit: dict[str, dict[str, np.ndarray]] = {u: {} for u in AGG_UNITS}
    for _, label, column in nn.PROTOCOLS:
        labels = frame_index[column].to_numpy()
        train = emb_int[labels == "train"]
        val_mask = labels == "val"
        per_frame[label] = nn.nearest_max_cosine(
            emb_int[val_mask], train, chunk
        )
        for unit in AGG_UNITS:
            grouped = pd.DataFrame({
                "unit": frame_index.loc[val_mask, unit].to_numpy(),
                "cos": per_frame[label],
            }).groupby("unit")["cos"].mean()
            per_unit[unit][label] = grouped.to_numpy()
        print(
            f"[{label}] val={int(val_mask.sum())} train={len(train)} "
            f"val_sources={len(per_unit['source_key'][label])}"
        )
    return per_frame, per_unit


def pairwise_stats(
    per_protocol: dict[str, np.ndarray],
) -> list[tuple[tuple[str, str], dict]]:
    """Runs every pairwise protocol contrast with a Holm-corrected p.

    Args:
        per_protocol: Protocol display label -> per-unit mean cosines.

    Returns:
        List of ((label_a, label_b), result) in canonical pair order, where
        result is the paper_stats.mann_whitney dict plus a "p_holm" key.
    """
    order = list(per_protocol)
    pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]
    results = [
        mann_whitney(per_protocol[a], per_protocol[b]) for a, b in pairs
    ]
    for result, p_adj in zip(results, holm([r["p"] for r in results])):
        result["p_holm"] = p_adj
    return list(zip(pairs, results))


def _bar_label(ax, i: float, mean_v: float) -> None:
    """Writes the mean value just above the bar."""
    ax.text(
        i, mean_v + 0.006, f"{mean_v:.3f}",
        ha="center", va="bottom", color="black",
        fontsize=HEADLINE_VALUE_FS,
    )


def fig_headline(data: dict[str, np.ndarray], path: Path) -> None:
    """Single bar per protocol: mean cosine similarity.

    Args:
        data: Protocol display label -> per-val-frame nearest-train cosine.
        path: Destination PNG path.
    """
    order = list(data)
    fig, ax = plt.subplots(figsize=TSNE_FIGSIZE)
    means = []
    for i, label in enumerate(order):
        mean_v = float(data[label].mean())
        means.append(mean_v)
        bar_color = SPLIT_COLORS[nn.PROTO_KEY[label]]
        ax.bar(
            i, mean_v, width=0.62,
            color=bar_color,
            edgecolor="black", linewidth=0.6,
        )
        _bar_label(ax, i, mean_v)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(
        [lbl.split()[0] for lbl in order], fontsize=HEADLINE_TICK_FS
    )
    ax.set_ylim(0.70, max(means) + 0.045)
    ax.set_yticks(np.arange(0.70, 1.001, 0.05))
    ax.tick_params(axis="y", labelsize=HEADLINE_TICK_FS)
    ax.set_ylabel(Y_LABEL, fontsize=HEADLINE_LABEL_FS)
    ax.set_title(
        "Mean similarity between train/val partitions",
        fontsize=HEADLINE_TITLE_FS,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def write_sidecar(
    data: dict[str, np.ndarray], near_dup: float, path: Path
) -> None:
    """Writes the per-protocol summary numbers behind the figures."""
    rows = []
    for label, v in data.items():
        rows.append({
            "protocol": label,
            "n_val_frames": int(v.size),
            "mean": round(float(v.mean()), 4),
            "p95": round(float(np.percentile(v, 95)), 4),
            "max": round(float(v.max()), 4),
            f"frac_ge_{near_dup:g}": round(float((v >= near_dup).mean()), 4),
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


def write_stats_sidecar(
    per_unit: dict[str, dict[str, np.ndarray]], path: Path
) -> None:
    """Writes every pairwise contrast, for each aggregation unit.

    Both units are recorded, not just PRIMARY_UNIT, so the sidecar shows on
    its face that the verdict does not depend on which one was chosen.

    Args:
        per_unit: collect()'s second return value.
        path: Destination CSV path.
    """
    rows = []
    for unit, per_protocol in per_unit.items():
        for (a, b), r in pairwise_stats(per_protocol):
            rows.append({
                "unit": unit,
                "protocol_a": a,
                "protocol_b": b,
                "n_a": r["n_a"],
                "n_b": r["n_b"],
                "hl_diff": round(r["hl_diff"], 4),
                "ci_lo": round(r["ci_lo"], 4),
                "ci_hi": round(r["ci_hi"], 4),
                "u": r["u"],
                "p_raw": r["p"],
                "p_holm": r["p_holm"],
                "marker": sig_label(r["p_holm"]),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(df.to_string(index=False))


def main() -> None:
    """Collects the nearest-neighbor arrays and renders the headline figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--near-dup", type=float, default=0.95)
    args = parser.parse_args()

    data, per_unit = collect(args.chunk)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_headline(
        data, args.out_dir / "fig_split_similarity_headline.png"
    )
    write_sidecar(data, args.near_dup, SIDECAR)
    write_stats_sidecar(per_unit, STATS_SIDECAR)
    print(f"wrote {args.out_dir / 'fig_split_similarity_headline.png'}")
    print(f"wrote {SIDECAR}")
    print(f"wrote {STATS_SIDECAR}")


if __name__ == "__main__":
    main()
