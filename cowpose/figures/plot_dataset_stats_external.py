"""Figure 3b: External test set -- per-keypoint visibility, IVD vs OVD.

Reads every label file in the held-out external pose test set, split into
IVD (farm-camera "similar" sources) and OVD (internet-footage "dissimilar"
sources) per results/external_test_similarity_split.yaml, and renders
each keypoint's v=0/v=1/v=2 visibility breakdown as two side-by-side
triplets (IVD, then OVD).
Output: figures/output/fig3_dataset_stats_external.png
"""
import os
import pathlib

import matplotlib

matplotlib.use("Agg")
from cowpose import paths
from cowpose.eval.eval_external_test import DATA_YAML
from cowpose.eval.eval_external_test import group_by_source
from cowpose.eval.eval_external_test import load_sources
from cowpose.eval.eval_external_test import SELECTION
from cowpose.figures.plot_dataset_stats import compute_visibility_counts
from cowpose.figures.plot_dataset_stats import keypoint_slot_positions
from cowpose.figures.plot_dataset_stats import kp_color
from cowpose.figures.plot_dataset_stats import KP_NAMES
from cowpose.figures.plot_dataset_stats import load_visibility_for_images
from cowpose.figures.plot_dataset_stats import VIS_HATCHES
import matplotlib.pyplot as plt
import yaml

SPLIT_YAML = paths.RESULTS / "external_test_similarity_split.yaml"
OUT = paths.FIGURES / "fig3_dataset_stats_external.png"

# IVD (farm cameras) drawn at full alpha, OVD (internet clips) lighter, so
# the two subsets stay distinguishable even where their colors and hatches
# match (color/hatch encode anatomical group + visibility, not subset).
SUBSET_ALPHAS = {"IVD": 0.85, "OVD": 0.5}


def load_subset_images():
    """Groups the external test images by source, then by IVD/OVD.

    Returns:
        Dict {"IVD": [Path, ...], "OVD": [Path, ...]}.
    """
    base = yaml.safe_load(DATA_YAML.read_text())
    split_dir = pathlib.Path(base["path"]) / base["test"]
    groups = group_by_source(split_dir, load_sources(SELECTION))

    split_def = yaml.safe_load(SPLIT_YAML.read_text())
    ivd_sources = set(split_def["similar"])
    ovd_sources = set(split_def["dissimilar"])

    return {
        "IVD": [img for s in ivd_sources for img in groups.get(s, [])],
        "OVD": [img for s in ovd_sources for img in groups.get(s, [])],
    }


def main() -> None:
    """Loads external test stats, renders the IVD/OVD panel, and saves PNG."""
    subset_images = load_subset_images()
    print(f"IVD: {len(subset_images['IVD'])} images, "
          f"OVD: {len(subset_images['OVD'])} images")

    subset_counts = {}
    for subset, images in subset_images.items():
        vis_arr = load_visibility_for_images(images)
        print(f"  {subset}: {vis_arr.shape[0]} instances")
        subset_counts[subset] = compute_visibility_counts(vis_arr)

    fig, ax = plt.subplots(figsize=(26, 7))
    fig.patch.set_facecolor("white")

    bar_width = 1.0
    triplet_width = 3 * bar_width
    subset_gap = 0.6
    unit_width = 2 * triplet_width + subset_gap
    subset_offsets = {"IVD": 0.0, "OVD": triplet_width + subset_gap}

    kp_order, lefts, boundaries = keypoint_slot_positions(unit_width=unit_width)

    for i in kp_order:
        left = lefts[i]
        color = kp_color(i)
        for subset in ("IVD", "OVD"):
            sub_left = left + subset_offsets[subset]
            for offset, level in enumerate((0, 1, 2)):
                x = sub_left + (offset + 0.5) * bar_width
                ax.bar(x, subset_counts[subset][level][i], width=bar_width,
                      color=color, alpha=SUBSET_ALPHAS[subset],
                      edgecolor="black", linewidth=0.5,
                      hatch=VIS_HATCHES[level], zorder=3)

    trans = ax.get_xaxis_transform()
    for i in kp_order:
        left = lefts[i]
        for subset in ("IVD", "OVD"):
            sub_center = left + subset_offsets[subset] + 1.5 * bar_width
            ax.text(sub_center, -0.03, subset, transform=trans, ha="center",
                   va="top", fontsize=15, clip_on=False)
        kp_lo = left
        kp_hi = left + unit_width
        line_y, label_y = -0.10, -0.13
        ax.plot([kp_lo, kp_hi], [line_y, line_y], transform=trans,
               color="black", linewidth=1.0, clip_on=False)
        ax.text((kp_lo + kp_hi) / 2, label_y, KP_NAMES[i], transform=trans,
               ha="right", va="top", fontsize=21, rotation=30,
               rotation_mode="anchor", clip_on=False)

    ax.set_xticks([])
    ax.set_xlim(-1.0, max(lefts[i] for i in kp_order) + unit_width + 1.0)

    ax.set_ylabel("Number of samples", fontsize=21)
    ax.set_title("Test (IVD and OVD)",
                fontsize=21)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=21)

    for b in boundaries:
        ax.axvline(b, color="#cccccc", lw=0.8, zorder=1)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
