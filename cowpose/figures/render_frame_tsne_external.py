"""Frame-level DINOv3 t-SNE of the training set plus the external pose test set.

render_frame_tsne.py renders five t-SNE panels over the training frames
of $COWPOSE_DATA only. None of them show the external
pose test set ($COWPOSE_EXTERNAL/test), which is
task-disjoint from training by construction (48 held-out CVAT project-9 tasks).

This standalone script lays out the training frames and the external test frames
in one shared embedding so we can see whether the external set falls inside or
outside the training manifold:

  tsne_frames_with_external.png
      external-test frames  -- purple    #8000ff  (128, 0, 255)
      every other frame     -- dark grey #404040  (64, 64, 64)

It reuses render_frame_tsne.embed_frames / project / _load_cache verbatim, so the
DINOv3 recipe (facebook/dinov3-vitb16-pretrain-lvd1689m CLS token, L2 norm), the
PCA(32) + t-SNE recipe, and RANDOM_STATE are identical. Importing that module
also applies matplotlib.use("Agg") and the paper_style (Times New Roman) rc; its
main() stays behind an if __name__ guard and does not run on import.

t-SNE has no transform() for new points, so this is a fresh PCA + t-SNE over all
~70,832 rows. The magenta training cloud here is therefore NOT pixel-aligned with
the existing frame_tsne/ panels; only the recipe is shared. Nothing under
work/scene_clustering/frame_tsne/ is read for its layout or modified.

Outputs (all new) under work/scene_clustering/frame_tsne_external/:
    external_embeddings.npy      (n_external, 768)
    combined_tsne_coords.npy     (62380 + n_external, 2)
    combined_index.csv
    tsne_frames_with_external.png

Usage:

    # smoke: strided 500 training + 500 external, writes to
    # frame_tsne_external/smoke/, never touches the main caches
    python -m cowpose.figures.render_frame_tsne_external --limit 500

    # full run (embed ~5 min + combined t-SNE ~15-25 min), backgrounded
    python -m cowpose.figures.render_frame_tsne_external \
        > /tmp/frame_tsne_external.log 2>&1 &

    # re-render only, reusing cached embeddings + coords
    python -m cowpose.figures.render_frame_tsne_external --render-only
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cowpose import paths
from cowpose.figures.render_frame_tsne import _label_tsne_axes
from cowpose.figures.render_frame_tsne import _load_cache
from cowpose.figures.render_frame_tsne import embed_frames
from cowpose.figures.render_frame_tsne import MODEL_ID
from cowpose.figures.render_frame_tsne import PERPLEXITY
from cowpose.figures.render_frame_tsne import project
from cowpose.figures.render_frame_tsne import SAVE_DPI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# render_frame_tsne exposes MODEL_ID for provenance in the log line only.
_ = MODEL_ID

EXT_ROOT = Path("$COWPOSE_EXTERNAL/test")
OUT_DIR = paths.SCENE / "frame_tsne_external"

FRAME_EMB = paths.SCENE / "frame_tsne/frame_embeddings.npy"
FRAME_INDEX = paths.SCENE / "frame_tsne/frame_index.csv"

EXT_EMB_PATH = OUT_DIR / "external_embeddings.npy"
COMBINED_COORDS = OUT_DIR / "combined_tsne_coords.npy"
COMBINED_INDEX = OUT_DIR / "combined_index.csv"

TEST_PURPLE = "#8000ff"  # (128, 0, 255)
OTHER_GREY = "#404040"  # (64, 64, 64)

# 2x matplotlib's defaults (title 'large' = 12 pt, legend 'medium' = 10 pt)
# so the panel stays readable in a slide deck.
TITLE_FONTSIZE = 24
LEGEND_FONTSIZE = 20


def load_training_table() -> tuple[pd.DataFrame, np.ndarray]:
    """Loads the cached training frame table and embeddings from frame_tsne/.

    Returns:
        (frames_df, frame_emb) where frames_df has the render_frame_tsne
        columns (path, basename, ...) and frame_emb is (len(frames_df), 768).

    Raises:
        SystemExit: If either cache is missing or their row counts disagree.
    """
    if not FRAME_INDEX.exists() or not FRAME_EMB.exists():
        raise SystemExit(
            f"missing training cache ({FRAME_INDEX} / {FRAME_EMB}); run "
            f"render_frame_tsne.py (full, no --limit) first"
        )
    frames_df = pd.read_csv(FRAME_INDEX)
    frame_emb = np.load(FRAME_EMB)
    if len(frames_df) != len(frame_emb):
        raise SystemExit(
            f"stale training cache: {FRAME_INDEX} has {len(frames_df)} rows "
            f"but {FRAME_EMB} has {len(frame_emb)}; rerun render_frame_tsne.py"
        )
    print(f"training cache: {len(frames_df)} frames, emb {frame_emb.shape}")
    return frames_df, frame_emb


def enumerate_external(limit: int | None) -> list[str]:
    """Lists the external test frames in sorted order, with optional striding.

    Args:
        limit: If set, keep an evenly strided subsample of `limit` frames
            (same idiom as render_frame_tsne.enumerate_frames).

    Returns:
        Absolute image paths as strings, in canonical (sorted) order.

    Raises:
        SystemExit: If no PNGs are found under EXT_ROOT (wrong host or path).
    """
    frames = sorted(str(p) for p in EXT_ROOT.glob("*.png"))
    if not frames:
        raise SystemExit(
            f"no *.png under {EXT_ROOT}; set COWPOSE_EXTERNAL to the "
            f"external test set root"
        )
    print(f"enumerated {len(frames)} external test frames")
    if limit is not None:
        step = max(1, len(frames) // limit)
        frames = frames[::step][:limit]
        print(f"[smoke] strided sample of {len(frames)} external frames "
              f"(every {step}th)")
    return frames


def render(combined_df: pd.DataFrame, coords: np.ndarray,
           out_path: Path) -> None:
    """Renders the one combined panel: grey training under purple external.

    Args:
        combined_df: Table with an is_external bool column, row-aligned to
            coords (training rows first, then external rows).
        coords: 2D t-SNE coordinates, shape (len(combined_df), 2).
        out_path: Destination PNG path.
    """
    is_ext = combined_df["is_external"].to_numpy()
    colors = np.where(is_ext, TEST_PURPLE, OTHER_GREY)
    # Draw the grey majority first, then the ~8k purple minority on top so
    # the external set is not buried (same idea as render_frame_tsne).
    order = np.concatenate([np.where(~is_ext)[0], np.where(is_ext)[0]])
    n_train = int((~is_ext).sum())
    n_ext = int(is_ext.sum())

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(
        coords[order, 0], coords[order, 1],
        c=colors[order],
        s=8, alpha=0.35, edgecolors="none", rasterized=True,
    )
    _label_tsne_axes(ax)
    ax.set_title(
        "DINOv3 embeddings with external test data",
        fontsize=TITLE_FONTSIZE,
    )
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=TEST_PURPLE, markersize=9,
                   label=f"test (n={n_ext})"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=OTHER_GREY, markersize=9,
                   label=f"train/val (n={n_train})"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True,
              fontsize=LEGEND_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> None:
    """Load training cache -> embed external -> combined t-SNE -> render."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None,
                   help="Smoke mode: strided N training + N external frames, "
                        "write to frame_tsne_external/smoke/, do not touch "
                        "the main caches.")
    p.add_argument("--render-only", action="store_true",
                   help="Reuse cached external embeddings + combined coords; "
                        "only re-render.")
    p.add_argument("--force", action="store_true",
                   help="Ignore existing caches and recompute everything.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--perplexity", type=float, default=PERPLEXITY)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = p.parse_args()

    smoke = args.limit is not None
    out_dir = OUT_DIR / "smoke" if smoke else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_emb_path = out_dir / "external_embeddings.npy" if smoke else EXT_EMB_PATH
    coords_path = (
        out_dir / "combined_tsne_coords.npy" if smoke else COMBINED_COORDS
    )
    index_path = out_dir / "combined_index.csv" if smoke else COMBINED_INDEX
    png_path = out_dir / "tsne_frames_with_external.png"

    frames_df, frame_emb = load_training_table()
    if smoke:
        step = max(1, len(frames_df) // args.limit)
        frames_df = frames_df.iloc[::step].head(args.limit).reset_index(
            drop=True)
        frame_emb = frame_emb[::step][:args.limit]
        print(f"[smoke] strided sample of {len(frames_df)} training frames "
              f"(every {step}th)")

    ext_paths = enumerate_external(args.limit)

    ext_emb = _load_cache(ext_emb_path, len(ext_paths), args.force)
    if ext_emb is None:
        if args.render_only:
            raise SystemExit(
                f"--render-only but no usable external embedding cache at "
                f"{ext_emb_path}"
            )
        print(f"embedding {len(ext_paths)} external frames on {args.device} ...")
        ext_emb = embed_frames(ext_paths, args.batch_size, args.device)
        np.save(ext_emb_path, ext_emb)
        print(f"wrote {ext_emb_path} {ext_emb.shape}")

    # Fixed order: training rows first, then external rows, so every row index
    # stays aligned to the stacked embedding matrix.
    train_rows = frames_df.copy()
    train_rows["is_external"] = False
    ext_rows = pd.DataFrame({
        "path": [str(p) for p in ext_paths],
        "basename": [Path(p).name for p in ext_paths],
        "is_external": True,
    })
    combined_df = pd.concat([train_rows, ext_rows], ignore_index=True)
    combined_df.to_csv(index_path, index=False)
    print(f"wrote {index_path} ({len(combined_df)} rows, "
          f"{int(combined_df['is_external'].sum())} external)")

    emb_all = np.vstack([frame_emb, ext_emb]).astype(np.float32)
    assert len(emb_all) == len(combined_df), (
        f"emb_all {len(emb_all)} != combined_df {len(combined_df)}"
    )

    coords = _load_cache(coords_path, len(combined_df), args.force)
    if coords is None:
        if args.render_only:
            raise SystemExit(
                f"--render-only but no usable combined coords cache at "
                f"{coords_path}"
            )
        coords = project(emb_all, args.perplexity)
        np.save(coords_path, coords)
        print(f"wrote {coords_path} {coords.shape}")

    render(combined_df, coords, png_path)
    print(f"[done] combined panel in {out_dir}")


if __name__ == "__main__":
    main()
