"""Figure 3: Dataset overview -- per-keypoint visibility breakdown.

Reads every label file in the cross-session train+val split for
per-keypoint visibility (v=0 not-labeled, v=1 occluded, v=2 visible).
Output: figures/output/fig3_dataset_stats.png
"""
import os
import random

import matplotlib

matplotlib.use("Agg")
from cowpose import \
    paper_style  # noqa: F401  pylint: disable=unused-import
from cowpose import paths
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

CROSS_SESSION_TRAIN = "$COWPOSE_DATA/train_cross_session.txt"
VAL_CROSS_SESSION = "$COWPOSE_DATA/val_cross_session.txt"
OUT = os.path.join(paths.FIGURES, "fig3_dataset_stats.png")

SAMPLE_N = None  # None -> use every frame in the split

KP_NAMES = [
    "Nose", "Eye",
    "FarForeFoot", "FarForeFetlock", "FarForeKnee",
    "NearForeFoot", "NearForeFetlock", "NearForeKnee",
    "Withers", "Back", "TuberCoxae", "Tailhead",
    "FarHindHoof", "FarHindFetlock", "FarHindHock",
    "NearHindHoof", "NearHindFetlock", "NearHindHock",
    "Hipjoint", "Ischium",
]
assert len(KP_NAMES) == 20

GROUPS = {
    "Head": [0, 1],
    "Far Fore Limb": [2, 3, 4],
    "Near Fore Limb": [5, 6, 7],
    "Back": [8, 9, 10, 11],
    "Far Hind Limb": [12, 13, 14],
    "Near Hind Limb": [15, 16, 17],
    "Pelvis": [18, 19],
}
# Shared 5-color anatomical palette, kept identical to
# plot_per_keypoint_oks.py so Figure 2 and Figure 3 read the same.
# Far/Near halves of a limb share one base color; near limbs are rendered in
# a lighter shade of that color so the two sides are also distinguishable
# by color, not just by the keypoint name text.
STRUCTURAL_COLORS = {
    "Head": "#8e44ad",
    "Fore Limb": "#2e8b57",
    "Back": "#b8860b",
    "Hind Limb": "#c2185b",
    "Pelvis": "#006c94",
}
GROUP_TO_STRUCTURAL = {
    "Head": "Head",
    "Far Fore Limb": "Fore Limb",
    "Near Fore Limb": "Fore Limb",
    "Back": "Back",
    "Far Hind Limb": "Hind Limb",
    "Near Hind Limb": "Hind Limb",
    "Pelvis": "Pelvis",
}
NEAR_LIGHTEN_AMOUNT = 0.35

# Visibility-level hatch key, applied on top of a keypoint's anatomical
# color so a single 5-color palette can still show 3 visibility states.
# v=2 plain, v=1 dotted, v=0 dense cross-hatch (reads as "more absent").
VIS_HATCHES = {2: None, 1: "..", 0: "xx"}
VIS_LABELS = {2: "Visible (v=2)", 1: "Occluded (v=1)", 0: "Not labeled (v=0)"}


def lighten_color(hex_color: str, amount: float) -> str:
    """Blends a hex color toward white.

    Args:
        hex_color: Color as "#rrggbb".
        amount: Fraction of the way toward white, in [0, 1].

    Returns:
        The lightened color as "#rrggbb".
    """
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


GROUP_COLORS = {
    g: (
        lighten_color(STRUCTURAL_COLORS[GROUP_TO_STRUCTURAL[g]],
                      NEAR_LIGHTEN_AMOUNT)
        if g.startswith("Near ") else STRUCTURAL_COLORS[GROUP_TO_STRUCTURAL[g]]
    )
    for g in GROUPS
}


def kp_color(kp_idx: int) -> str:
    """Returns the group color for a given keypoint index.

    Args:
        kp_idx: Zero-based keypoint index (0-19).

    Returns:
        Hex color string for the anatomical group this keypoint belongs to,
        or a dark fallback color when the index is not in any group.
    """
    for group, idxs in GROUPS.items():
        if kp_idx in idxs:
            return GROUP_COLORS[group]
    return "#333333"


def keypoint_slot_positions(unit_width: float, kp_gap: float = 1.0,
                            group_gap: float = 2.0):
    """Lays out keypoint slots left-to-right in anatomical order.

    Args:
        unit_width: Width in x-data-units of one keypoint's plotting slot.
        kp_gap: Gap between consecutive keypoints within the same
            anatomical group.
        group_gap: Extra gap (on top of kp_gap) between the last keypoint
            of one anatomical group and the first of the next.

    Returns:
        Tuple (kp_order, lefts, boundaries):
            kp_order: Keypoint indices (0-19) in anatomical left-to-right
                order.
            lefts: Dict kp_idx -> x-position of that keypoint's slot's
                left edge.
            boundaries: X-positions to draw group divider lines at.
    """
    kp_order = [i for idxs in GROUPS.values() for i in idxs]
    lefts = {}
    boundaries = []
    x = 0.0
    prev_group = None
    for group, idxs in GROUPS.items():
        if prev_group is not None:
            x += group_gap
            boundaries.append(x - group_gap / 2)
        for j, i in enumerate(idxs):
            if j > 0:
                x += kp_gap
            lefts[i] = x
            x += unit_width
        prev_group = group
    return kp_order, lefts, boundaries


def load_visibility_for_images(image_paths) -> object:
    """Reads per-instance keypoint visibility flags for a list of images.

    Args:
        image_paths: Iterable of image file paths (str or Path); each
            image's YOLO-pose label file is expected alongside it with a
            .txt extension.

    Returns:
        Array of shape (N_instances, 20) with visibility flags in {0,1,2}.
    """
    vis_records = []
    for img_path in image_paths:
        label_path = str(img_path).replace(".png", ".txt")
        if not os.path.exists(label_path):
            continue
        try:
            with open(label_path, encoding="utf-8") as lf:
                for line in lf:
                    vals = line.strip().split()
                    if len(vals) != 65:
                        continue
                    # visibility at positions 5+3i+2 for i in 0..19 (0-indexed)
                    vis = [int(float(vals[5 + 3 * i + 2])) for i in range(20)]
                    vis_records.append(vis)
        # Silently skips malformed or missing label files.
        except Exception:  # pylint: disable=broad-except
            continue

    return np.array(vis_records, dtype=np.int8)  # shape (N_instances, 20)


def sample_visibility(
    cross_session_txt: str,
    n_frames: "int | None" = SAMPLE_N,
    seed: int = 42,
) -> object:
    """Loads label files from a split text file for visibility.

    When n_frames is None or >= dataset size, uses every frame; otherwise
    samples n_frames paths without replacement.

    Args:
        cross_session_txt: Path to the split text file.
        n_frames: Number of frames to sample, or None for all frames.
        seed: Random seed for reproducible sampling.

    Returns:
        Array of shape (n_instances, 20) with visibility flags (vis==2 -> 2).
    """
    with open(cross_session_txt, encoding="utf-8") as f:
        all_paths = [line.strip() for line in f if line.strip()]
    if n_frames is None or n_frames >= len(all_paths):
        sample = all_paths
    else:
        rng = random.Random(seed)
        sample = rng.sample(all_paths, n_frames)

    return load_visibility_for_images(sample)


def compute_visibility_counts(vis_arr: object) -> dict:
    """Returns per-keypoint instance counts at each visibility level.

    Args:
        vis_arr: Integer array of shape (N_instances, 20), values in
            {0, 1, 2}.

    Returns:
        Dict {0: array(20,), 1: array(20,), 2: array(20,)} of per-keypoint
        instance counts at that visibility level.
    """
    return {level: (vis_arr == level).sum(axis=0) for level in (0, 1, 2)}


def draw_group_legend(ax, bbox_to_anchor=(0.3, -0.20),
                      persist=True) -> None:
    """Adds the anatomical-group color legend below the axes.

    Args:
        ax: The Axes to attach the legend to.
        bbox_to_anchor: Legend anchor point, in axes coordinates.
    """
    group_patches = [
        mpatches.Patch(color=c, label=g) for g, c in STRUCTURAL_COLORS.items()
    ]
    group_legend = ax.legend(
        handles=group_patches, loc="upper center",
        bbox_to_anchor=bbox_to_anchor, ncol=1,
        fontsize=16, framealpha=0.9, title="Anatomical group",
        title_fontsize=16)
    if persist:
        ax.add_artist(group_legend)


def draw_visibility_legend(ax, bbox_to_anchor=(0.7, -0.20),
                           persist=True) -> None:
    """Adds the v0/v1/v2 hatch-pattern legend below the axes.

    Args:
        ax: The Axes to attach the legend to.
        bbox_to_anchor: Legend anchor point, in axes coordinates.
        persist: Whether another legend will be added to this Axes after
            this one. matplotlib only keeps the most recent ax.legend()
            call as the Axes' "current" legend unless earlier ones are
            explicitly kept alive via add_artist -- but add_artist-ing the
            *last* legend on the Axes breaks its bbox_inches="tight"
            extent and drops every legend from the saved figure, so the
            final legend call for a figure must pass persist=False.
    """
    vis_patches = [
        mpatches.Patch(facecolor="white", edgecolor="black",
                       hatch=VIS_HATCHES[level], label=VIS_LABELS[level])
        for level in (2, 1, 0)
    ]
    vis_legend = ax.legend(handles=vis_patches, loc="upper center",
                          bbox_to_anchor=bbox_to_anchor, ncol=1,
                          fontsize=16, framealpha=0.9, title="Visibility",
                          title_fontsize=16)
    if persist:
        ax.add_artist(vis_legend)


def main() -> None:
    """Loads dataset stats, renders the visibility-count panel, and saves PNG."""
    with open(CROSS_SESSION_TRAIN, encoding="utf-8") as f:
        n_train = sum(1 for line in f if line.strip())
    with open(VAL_CROSS_SESSION, encoding="utf-8") as f:
        n_val = sum(1 for line in f if line.strip())
    print(f"Reading {n_train} train + {n_val} val label files for visibility stats...")
    vis_arr = np.concatenate([
        sample_visibility(CROSS_SESSION_TRAIN),
        sample_visibility(VAL_CROSS_SESSION),
    ])
    print(f"  Got {vis_arr.shape[0]} instances from {n_train + n_val} train+val images")
    counts = compute_visibility_counts(vis_arr)

    fig, ax = plt.subplots(figsize=(14, 6.5))
    fig.patch.set_facecolor("white")

    bar_width = 1.0
    kp_order, lefts, boundaries = keypoint_slot_positions(unit_width=3 * bar_width)

    for i in kp_order:
        left = lefts[i]
        color = kp_color(i)
        for offset, level in enumerate((0, 1, 2)):
            x = left + (offset + 0.5) * bar_width
            ax.bar(x, counts[level][i], width=bar_width, color=color,
                  alpha=0.82, edgecolor="black", linewidth=0.5,
                  hatch=VIS_HATCHES[level], zorder=3)

    ax.set_xticks([lefts[i] + 1.5 * bar_width for i in kp_order])
    ax.set_xticklabels([KP_NAMES[i] for i in kp_order], fontsize=14,
                       rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-1.0, max(lefts[i] for i in kp_order) + 3 * bar_width + 1.0)

    ax.set_ylabel("Number of samples", fontsize=16)
    ax.set_title("Training and Validation", fontsize=18)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=16)

    for b in boundaries:
        ax.axvline(b, color="#cccccc", lw=0.8, zorder=1)

    draw_visibility_legend(ax)
    draw_group_legend(ax, persist=False)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
