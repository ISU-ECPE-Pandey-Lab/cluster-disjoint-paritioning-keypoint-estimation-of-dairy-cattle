"""Per-video DINOv3 cosine-similarity and occlusion table for the external set.

For each of the 42 held-out external-test source videos this writes one row
pairing two objective, continuous measurements of "how unlike training data
is this footage":

  * ``mean_nn_cosine`` -- the mean, over the source's frames, of each frame's
    nearest-neighbor DINOv3 cosine similarity to the full 62,380-frame
    train+val pool (all three split protocols pooled, since the reference is
    "the training/val dataset" as a whole, not any one protocol's train set).
  * ``pct_occluded`` -- the mean over the seven anatomical groups of the
    not-clearly-visible ground-truth keypoint share (visibility flag v < 2),
    copied unchanged from ``results/external_test_pckh_per_source.csv``.
    Kept for reference/backward compatibility; superseded below.
  * ``occlusion_percent`` -- the percent of occluded keypoints in the video:
    every annotated instance across every frame of the source is pooled,
    and occlusion_percent = 100 * (total keypoints with v != 2) / (total
    keypoints = n_instances * k_max). 0 = no occlusion, 100 = fully
    occluded. This is the occlusion measure used by the SOI.

The existing "internet" vs "non-internet" label (``^p9::(IMG|EID)_`` on the
source key) is carried through as ``current_label`` for validation only --
this script does not use it to decide anything. Nothing is re-embedded and no
GPU is used: every embedding is already cached on disk by
render_frame_tsne.py / render_frame_tsne_external.py.

Output: results/tables/external_similarity_occlusion_per_video.{csv,xlsx,tex}

Typical usage example:

    python -m cowpose.eval.build_external_similarity_occlusion_table
"""

from __future__ import annotations

import pathlib
import re

# eval_external_test defines the canonical source grouping; eval_pckh_per_source
# defines the canonical short-name join key. Reuse both rather than
# recomputing source keys from scratch.
from cowpose import paths
from cowpose.eval import eval_external_test as ext
from cowpose.eval import eval_pckh_per_source as pckh_mod
import numpy as np
import pandas as pd
import yaml

SCENE = paths.SCENE
FRAME_EMB = SCENE / "frame_tsne" / "frame_embeddings.npy"
FRAME_INDEX = SCENE / "frame_tsne" / "frame_index.csv"
EXT_EMB = SCENE / "frame_tsne_external" / "external_embeddings.npy"
COMBINED_INDEX = SCENE / "frame_tsne_external" / "combined_index.csv"
OCC_CSV = paths.RESULTS / "external_test_pckh_per_source.csv"
OUT_DIR = paths.TABLES
OUT_STEM = "external_similarity_occlusion_per_video"

# Copied verbatim from the occlusion-vs-PCKh analysis -- the canonical
# scalar-occlusion definition; do not invent a differently-weighted variant.
NOTVIS_COLS = [
    "notvis_pct_head",
    "notvis_pct_far_fore_limb",
    "notvis_pct_near_fore_limb",
    "notvis_pct_back",
    "notvis_pct_far_hind_limb",
    "notvis_pct_near_hind_limb",
    "notvis_pct_pelvis",
]

# Copied verbatim from the farm-only external evaluation -- the
# regex behind the incumbent "farm" vs "internet" label, kept here only as a
# validation reference column.
KEEP_RE = re.compile(r"^p9::(IMG|EID)_")

N_TRAIN_VAL_EXPECTED = 62_380
N_EXTERNAL_EXPECTED = 9_954
N_SOURCES_EXPECTED = 42


def l2(mat: np.ndarray) -> np.ndarray:
    """Returns mat with unit-L2 rows (zero rows left as zeros)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.clip(norms, 1e-12, None)).astype(np.float32)


def nn_max_cosine(query: np.ndarray, target: np.ndarray,
                   chunk: int = 4096) -> np.ndarray:
    """For each L2-normalized query row, its max dot product over target rows."""
    out = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), chunk):
        out[i:i + chunk] = (query[i:i + chunk] @ target.T).max(axis=1)
    return out


def load_train_val_embeddings() -> np.ndarray:
    """Loads and L2-normalizes the full cached train+val embedding pool.

    Returns:
        (62380, 768) float32 array, one row per cleaned train/val frame,
        pooled across every split protocol.
    """
    emb = l2(np.load(FRAME_EMB))
    idx = pd.read_csv(FRAME_INDEX, low_memory=False)
    assert len(emb) == len(idx) == N_TRAIN_VAL_EXPECTED, (
        f"train/val embedding cache misaligned or stale: "
        f"{len(emb)} embeddings, {len(idx)} index rows, "
        f"expected {N_TRAIN_VAL_EXPECTED}"
    )
    return emb


def load_external_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    """Loads and L2-normalizes the cached external-test embeddings.

    combined_index.csv holds training rows first, then external rows
    (render_frame_tsne_external.py); filtering is_external==True reproduces
    external_embeddings.npy's row order exactly, since both are built from
    the same sorted glob of external PNGs.

    Returns:
        Tuple of the (9954, 768) L2-normalized embedding matrix and its
        row-aligned index frame (columns include "basename").
    """
    raw = np.load(EXT_EMB)
    combined = pd.read_csv(COMBINED_INDEX, low_memory=False)
    ext_rows = combined[combined["is_external"].astype(bool)].reset_index(drop=True)
    assert len(ext_rows) == len(raw) == N_EXTERNAL_EXPECTED, (
        f"external embedding cache misaligned or stale: {len(raw)} "
        f"embeddings, {len(ext_rows)} is_external index rows, expected "
        f"{N_EXTERNAL_EXPECTED}"
    )
    return l2(raw), ext_rows


def source_groups() -> dict[str, list[pathlib.Path]]:
    """Returns the kept external-test images bucketed by source video."""
    base = yaml.safe_load(ext.DATA_YAML.read_text())
    split_dir = pathlib.Path(base["path"]) / base["test"]
    return ext.group_by_source(split_dir, ext.load_sources(ext.SELECTION))


def per_video_cosine(nn_cos: np.ndarray, ext_rows: pd.DataFrame,
                      groups: dict[str, list[pathlib.Path]]) -> pd.DataFrame:
    """Aggregates per-frame NN cosine similarity into one row per source.

    Args:
        nn_cos: (9954,) per-frame nearest-neighbor cosine to train+val,
            aligned to ext_rows.
        ext_rows: Row-aligned index frame from load_external_embeddings().
        groups: Source key to image paths, from source_groups().

    Returns:
        One row per source: source, n_frames, mean/median/std_nn_cosine.
    """
    basename_to_row = {b: i for i, b in enumerate(ext_rows["basename"])}
    total_bucketed = sum(len(v) for v in groups.values())
    assert total_bucketed == len(ext_rows), (
        f"group_by_source bucketed {total_bucketed} images but the t-SNE "
        f"cache holds {len(ext_rows)} external rows -- the two pipelines "
        f"have diverged from the frozen external-test pull"
    )

    rows = []
    for source, images in groups.items():
        missing = [img.name for img in images if img.name not in basename_to_row]
        assert not missing, (
            f"{source}: {len(missing)} images not found in the t-SNE cache "
            f"index, e.g. {missing[:3]}"
        )
        row_idx = [basename_to_row[img.name] for img in images]
        vals = nn_cos[row_idx]
        rows.append({
            "source": source,
            "n_frames": len(images),
            "mean_nn_cosine": float(vals.mean()),
            "median_nn_cosine": float(np.median(vals)),
            "std_nn_cosine": float(vals.std()),
        })
    frame = pd.DataFrame(rows)
    assert len(frame) == N_SOURCES_EXPECTED, (
        f"got {len(frame)} source videos, expected {N_SOURCES_EXPECTED}"
    )
    assert frame["n_frames"].sum() == N_EXTERNAL_EXPECTED
    return frame


def load_instances_with_bbox(
        txt_path: pathlib.Path) -> list[tuple[float, float, np.ndarray]]:
    """Reads one YOLO-pose label file's instances (bbox width/height + vis).

    Args:
        txt_path: Path to the label file beside an image.

    Returns:
        One (bw, bh, vis) tuple per annotated instance: bw/bh are the
        normalized bounding-box width/height (YOLO format fields 3, 4,
        already fractions of the image dimensions); vis is the (NUM_KP,)
        array of visibility flags (0/1/2).
    """
    if not txt_path.exists():
        return []
    num_kp = pckh_mod.NUM_KP
    out = []
    for line in txt_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5 + num_kp * 3:
            continue
        bw, bh = float(parts[3]), float(parts[4])
        vis = np.array([float(parts[5 + i * 3 + 2]) for i in range(num_kp)])
        out.append((bw, bh, vis))
    return out


def video_occlusion_ratio(
        all_instances: list[tuple[float, float, np.ndarray]],
        k_max: int) -> float | None:
    """Fraction of occluded keypoints, pooled over every instance in a video.

    Args:
        all_instances: (bw, bh, vis) tuples from load_instances_with_bbox,
            pooled across every annotated frame of one source video.
        k_max: Total keypoints per instance (20 here).

    Returns:
        (total keypoints with v != 2) / (n_instances * k_max), or None if
        the video has zero annotated instances.
    """
    if not all_instances:
        return None
    total_kp = len(all_instances) * k_max
    occluded_kp = sum(int((vis != 2).sum()) for _, _, vis in all_instances)
    return occluded_kp / total_kp


def per_video_occlusion_percent(
        groups: dict[str, list[pathlib.Path]]) -> pd.DataFrame:
    """Aggregates the per-video occlusion ratio into one row per source.

    Args:
        groups: Source key to image paths, from source_groups().

    Returns:
        Columns source, n_frames_annotated, occlusion_percent.
    """
    k_max = pckh_mod.NUM_KP
    rows = []
    for source, images in groups.items():
        all_instances = []
        n_frames_annotated = 0
        for img in images:
            instances = load_instances_with_bbox(img.with_suffix(".txt"))
            if instances:
                n_frames_annotated += 1
                all_instances.extend(instances)
        ratio = video_occlusion_ratio(all_instances, k_max)
        rows.append({
            "source": source,
            "n_frames_annotated": n_frames_annotated,
            "occlusion_percent": (
                100.0 * ratio if ratio is not None else float("nan")),
        })
    return pd.DataFrame(rows)


def load_occlusion() -> pd.DataFrame:
    """Reads the per-source occlusion table and reduces it to one scalar.

    Returns:
        Columns source_short, pct_occluded, and the 7 raw notvis_pct_* group
        columns, for every source except the TOTAL row.
    """
    occ = pd.read_csv(OCC_CSV)
    occ = occ[occ["source"] != "TOTAL"].copy()
    assert len(occ) == N_SOURCES_EXPECTED and occ["n_frames"].sum() == N_EXTERNAL_EXPECTED, (
        f"{OCC_CSV} looks stale ({len(occ)} sources, "
        f"{occ['n_frames'].sum()} frames; expected {N_SOURCES_EXPECTED} / "
        f"{N_EXTERNAL_EXPECTED}) -- re-run "
        f"'python -m cowpose.eval.eval_pckh_per_source --no-cache' first"
    )
    occ["pct_occluded"] = occ[NOTVIS_COLS].mean(axis=1)
    occ = occ.rename(columns={"source": "source_short"})
    return occ[["source_short", "pct_occluded", *NOTVIS_COLS]]


def build_table() -> pd.DataFrame:
    """Assembles the full 42-row per-video similarity/occlusion table."""
    train_val_emb = load_train_val_embeddings()
    ext_emb, ext_rows = load_external_embeddings()
    print(f"train+val pool: {len(train_val_emb)} frames; "
          f"external: {len(ext_emb)} frames")

    nn_cos = nn_max_cosine(ext_emb, train_val_emb, chunk=4096)

    groups = source_groups()
    cosine = per_video_cosine(nn_cos, ext_rows, groups)
    cosine["source_short"] = cosine["source"].map(pckh_mod._short)  # pylint: disable=protected-access

    occlusion = load_occlusion()
    table = cosine.merge(occlusion, on="source_short", how="left",
                          validate="one_to_one")
    assert table["pct_occluded"].notna().all(), (
        "some sources failed to join occlusion stats -- check source_short "
        "keys line up between group_by_source() and eval_pckh_per_source.csv"
    )

    oi_table = per_video_occlusion_percent(groups)
    table = table.merge(oi_table, on="source", how="left", validate="one_to_one")
    assert table["occlusion_percent"].notna().all(), (
        "some sources have zero annotated frames -- occlusion_percent is "
        "undefined for them; check the label files under the frozen "
        "external-test pull"
    )

    table["current_label"] = np.where(
        table["source"].map(lambda s: bool(KEEP_RE.match(s))),
        "farm", "internet")

    cols = ["source", "source_short", "n_frames", "mean_nn_cosine",
            "median_nn_cosine", "std_nn_cosine", "occlusion_percent",
            "n_frames_annotated", "pct_occluded",
            *NOTVIS_COLS, "current_label"]
    table = table[cols].sort_values("n_frames", ascending=False)
    return table.reset_index(drop=True)


def _to_latex(table: pd.DataFrame) -> str:
    """A booktabs fragment for the supplementary methods table."""
    cols = ["source_short", "n_frames", "mean_nn_cosine", "occlusion_percent",
            "current_label"]
    return table[cols].to_latex(
        index=False, escape=True, float_format="%.4f",
        caption=("Per-video DINOv3 nearest-neighbor cosine similarity to the "
                 "training/validation frame pool and Occlusion Percent "
                 "(percent of occluded keypoints, pooled over every "
                 "annotated instance in the video; 0 = none, 100 = fully "
                 "occluded), for every external-test source video. "
                 "current\\_label is "
                 "the incumbent internet/non-internet naming-convention "
                 "label, kept for reference only."),
        label="tab:ext_similarity_occlusion_per_video")


def main() -> None:
    table = build_table()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{OUT_STEM}.csv"
    xlsx_path = OUT_DIR / f"{OUT_STEM}.xlsx"
    tex_path = OUT_DIR / f"{OUT_STEM}.tex"

    table.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xl:
        summary_cols = ["source", "source_short", "n_frames",
                        "mean_nn_cosine", "median_nn_cosine",
                        "std_nn_cosine", "occlusion_percent", "pct_occluded",
                        "current_label"]
        table[summary_cols].to_excel(xl, sheet_name="per_video", index=False)
        detail_cols = ["source", "source_short", "n_frames_annotated",
                       *NOTVIS_COLS]
        table[detail_cols].to_excel(xl, sheet_name="occlusion_detail",
                                     index=False)
    tex_path.write_text(_to_latex(table), encoding="utf-8")

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(table[["source_short", "n_frames", "mean_nn_cosine",
                      "occlusion_percent", "current_label"]].to_string(index=False))
    print(f"\nwrote {csv_path}")
    print(f"wrote {xlsx_path}")
    print(f"wrote {tex_path}")


if __name__ == "__main__":
    main()
