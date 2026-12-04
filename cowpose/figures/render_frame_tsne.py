"""Frame-level DINOv3 t-SNE figures for the three pose-split protocols.

Paper 1's scene-clustering figures are all session-level (one DINOv3 preview
embedding per session, 95 points). This script rebuilds that figure family with
every frame in the cleaned pose dataset as an individual t-SNE sample, then
renders five panels off one shared 2D layout:

  1. tsne_frames_by_session.png        -- 95 shuffled high-contrast colors
  2. tsne_frames_by_cluster_K9.png     -- K=9 DINOv3 cluster (propagated from the
                                          session-level KMeans; the exact clusters
                                          the cluster-disjoint split is built on)
  3. tsne_frames_split_random.png             -- train (blue) vs val (red)
  4. tsne_frames_split_session_disjoint.png   -- train (blue) vs val (red)
  5. tsne_frames_split_cluster_disjoint_K9.png -- train (blue) vs val (red)

Embedding recipe (model id, CLS token, L2 normalization) and the PCA(32) + t-SNE
projection recipe are copied from cowpose.data.cluster_sessions_dinov3 so the frame
embeddings are comparable to the cached session ones; only t-SNE perplexity is
raised (15 -> 50) for the larger point count.

Each stage is cached under work/scene_clustering/frame_tsne/ so re-runs
that only tweak colors are instant (use --render-only).

Usage:

    # smoke: first 500 frames, writes to frame_tsne/smoke/, ~2 min
    python -m cowpose.figures.render_frame_tsne --limit 500

    # full run (embedding ~15-25 min + t-SNE ~10-15 min), backgrounded
    python -m cowpose.figures.render_frame_tsne > /tmp/frame_tsne.log 2>&1 &

    # re-render only, reusing cached embeddings + coords
    python -m cowpose.figures.render_frame_tsne --render-only
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import time

import matplotlib

matplotlib.use("Agg")
from cowpose import \
    paper_style  # noqa: F401  Times New Roman. pylint: disable=unused-import
from cowpose import paths
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import torch

DATA_ROOT = paths.DATA_ROOT
SPLITS_DIR = paths.SPLITS
CLUSTER_CSV = paths.SPLITS / "session_clusters_K9.csv"  # Frozen K=9 assignment.
CLUSTER_K9_CSV = CLUSTER_CSV
OUT_DIR = paths.SCENE / "frame_tsne"

EMB_PATH = OUT_DIR / "frame_embeddings.npy"
COORDS_PATH = OUT_DIR / "frame_tsne_coords.npy"
INDEX_PATH = OUT_DIR / "frame_index.csv"

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
PERPLEXITY = 50
PCA_COMPONENTS = 32
RANDOM_STATE = 1
SAVE_DPI = 600

# 2x matplotlib's defaults (title 'large' = 12 pt, legend 'medium' = 10 pt)
# so the panels stay readable in a slide deck.
TITLE_FONTSIZE = 24
LEGEND_FONTSIZE = 20
AXIS_LABEL_FONTSIZE = 20

TRAIN_BLUE = "#0000ff"  # pure blue (0, 0, 255)
VAL_RED = "#ff0000"  # pure red (255, 0, 0)
NONE_GREY = "#cccccc"

SESSION_RE = re.compile(r"^(p\d+_t\d+)")
K9_HOLDOUT = {2, 6}

# Expected per-split (train, val) frame counts -- asserted at enumerate time.
EXPECTED_COUNTS = {
    "random": (49842, 12538),
    "session": (56454, 5926),
    "cluster": (52489, 9891),
}


def enumerate_frames(limit: int | None) -> pd.DataFrame:
    """Builds the canonical frame table with per-split membership.

    Frames are listed in a fixed order (sorted train/*.png then sorted
    val/*.png) so the embedding array and every downstream artifact stay
    aligned by row index.

    Args:
        limit: If set, keep only the first `limit` frames (smoke mode).

    Returns:
        DataFrame with columns: path, basename, session, source_key,
        cluster_K9, split_random, split_session, split_cluster.
    """
    train_pngs = sorted((DATA_ROOT / "train").glob("*.png"))
    val_pngs = sorted((DATA_ROOT / "val").glob("*.png"))
    rows = [{"path": str(p), "basename": p.name, "split_random": "train"}
            for p in train_pngs]
    rows += [{"path": str(p), "basename": p.name, "split_random": "val"}
             for p in val_pngs]
    df = pd.DataFrame(rows)
    print(f"enumerated {len(df)} frames "
          f"(train dir {len(train_pngs)}, val dir {len(val_pngs)})")

    df["session"] = df["basename"].str.extract(SESSION_RE, expand=False)
    if df["session"].isna().any():
        bad = df.loc[df["session"].isna(), "basename"].head().tolist()
        raise ValueError(f"frames with no session token: {bad}")

    cl = pd.read_csv(CLUSTER_CSV)
    clk9 = pd.read_csv(CLUSTER_K9_CSV)
    sess2src = dict(zip(cl["session"], cl["source_key"]))
    sess2k9 = dict(zip(clk9["session"], clk9["cluster_K9"]))
    df["source_key"] = df["session"].map(sess2src)
    df["cluster_K9"] = df["session"].map(sess2k9)
    miss_src = sorted(set(df.loc[df["source_key"].isna(), "session"]))
    miss_k9 = sorted(set(df.loc[df["cluster_K9"].isna(), "session"]))
    if miss_src or miss_k9:
        raise ValueError(
            f"sessions missing source_key={miss_src} cluster_K9={miss_k9}"
        )
    df["cluster_K9"] = df["cluster_K9"].astype(int)

    df["split_session"] = _membership(
        df["basename"],
        SPLITS_DIR / "train_cross_session.txt",
        SPLITS_DIR / "val_cross_session.txt",
    )
    df["split_cluster"] = _membership(
        df["basename"],
        SPLITS_DIR / "train_cluster_disjoint_K9.txt",
        SPLITS_DIR / "val_cluster_disjoint_K9.txt",
    )

    for name, col in [
        ("random", "split_random"),
        ("session", "split_session"),
        ("cluster", "split_cluster"),
    ]:
        n_tr = int((df[col] == "train").sum())
        n_va = int((df[col] == "val").sum())
        n_none = int((df[col] == "none").sum())
        exp_tr, exp_va = EXPECTED_COUNTS[name]
        # print(f"[{name:>7}] train={n_tr} val={n_va} none={n_none} "
        #       f"(expected {exp_tr}/{exp_va})")
        if (n_tr, n_va, n_none) != (exp_tr, exp_va, 0):
            raise ValueError(
                f"{name} split counts {n_tr}/{n_va}/{n_none} "
                f"!= expected {exp_tr}/{exp_va}/0"
            )

    top = df["session"].value_counts()
    print(f"largest session {top.index[0]}: {top.iloc[0]} frames "
          f"({100 * top.iloc[0] / len(df):.1f}% of all frames)")

    if limit is not None:
        step = max(1, len(df) // limit)
        df = df.iloc[::step].head(limit).reset_index(drop=True)
        print(f"[smoke] strided sample of {len(df)} frames "
              f"(every {step}th), {df['session'].nunique()} sessions")
    return df


def _membership(
    basenames: pd.Series,
    train_txt: Path,
    val_txt: Path,
) -> pd.Series:
    """Maps each basename to 'train' / 'val' / 'none' for one split.

    Args:
        basenames: Series of frame basenames to classify.
        train_txt: List file whose lines' basenames are the train frames.
        val_txt: List file whose lines' basenames are the val frames.

    Returns:
        Series of 'train' / 'val' / 'none' aligned to `basenames`.
    """
    def names(txt: Path) -> set[str]:
        return {
            Path(ln.strip()).name
            for ln in txt.read_text().splitlines()
            if ln.strip()
        }

    train_names = names(train_txt)
    val_names = names(val_txt)
    return basenames.map(
        lambda b: "train" if b in train_names
        else ("val" if b in val_names else "none")
    )


def embed_frames(
    paths: list[str],
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Embeds frames with a frozen DINOv3 ViT, batched.

    Matches cowpose.data.cluster_sessions_dinov3: CLS token of the last hidden
    state, then per-row L2 normalization.

    Args:
        paths: Absolute image paths, in canonical order.
        batch_size: Number of images per forward pass.
        device: Torch device string ("cuda" or "cpu").

    Returns:
        Float32 array of shape (len(paths), hidden_dim), L2-normalized rows.
    """
    from transformers import AutoImageProcessor
    from transformers import AutoModel

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()

    out = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(paths), batch_size):
            chunk = paths[i:i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in chunk]
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            hs = model(**inputs).last_hidden_state[:, 0, :]
            out.append(hs.cpu().float().numpy())
            done = i + len(chunk)
            if done % 2000 < batch_size or done == len(paths):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  embedded {done}/{len(paths)} "
                      f"({rate:.0f} img/s)")
    emb = np.concatenate(out, axis=0)
    emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8, None)
    return emb.astype(np.float32)


def project(emb: np.ndarray, perplexity: float) -> np.ndarray:
    """PCA(32) then t-SNE(2D), matching the session-level recipe.

    Args:
        emb: L2-normalized embedding matrix, shape (n, d).
        perplexity: t-SNE perplexity.

    Returns:
        Float array of 2D coordinates, shape (n, 2).
    """
    n_components = min(PCA_COMPONENTS, emb.shape[0] - 1, emb.shape[1])
    x = PCA(n_components=n_components,
            random_state=RANDOM_STATE).fit_transform(emb)
    perp = min(perplexity, max(5.0, (emb.shape[0] - 1) / 3.0))
    print(f"t-SNE: n={emb.shape[0]} pca_dims={n_components} perplexity={perp}")
    return TSNE(
        n_components=2,
        perplexity=perp,
        init="pca",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit_transform(x)


def _scatter(ax, coords: np.ndarray, colors, order: np.ndarray) -> None:
    """Draws a rasterized scatter in a fixed point order, ticks off."""
    ax.scatter(
        coords[order, 0], coords[order, 1],
        c=np.asarray(colors)[order],
        s=8, alpha=0.35, edgecolors="none", rasterized=True,
    )
    _label_tsne_axes(ax)


def _label_tsne_axes(ax) -> None:
    """Clears ticks and labels the two t-SNE embedding axes."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("t-SNE 2", fontsize=AXIS_LABEL_FONTSIZE)


def render_by_session(df, coords, out_path: Path) -> None: # dont really use this one
    """Renders the t-SNE colored by session (95 shuffled colors)."""
    sessions = sorted(df["session"].unique())
    rng = np.random.default_rng(RANDOM_STATE)
    palette = matplotlib.colormaps["hsv"](
        np.linspace(0, 1, len(sessions), endpoint=False)
    )
    rng.shuffle(palette)
    sess2color = {s: palette[i] for i, s in enumerate(sessions)}
    colors = df["session"].map(sess2color).tolist()

    order = rng.permutation(len(df))
    fig, ax = plt.subplots(figsize=(9, 8))
    _scatter(ax, coords, colors, order)
    ax.set_title(
        f"DINOv3 t-SNE of {len(df)} frames, colored by session ",
        fontsize=TITLE_FONTSIZE,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"  wrote {out_path}")


def render_by_cluster(df, coords, out_path: Path) -> None:
    """Renders the t-SNE colored by propagated K=9 DINOv3 cluster."""
    clusters = sorted(df["cluster_K9"].unique())
    cmap = matplotlib.colormaps["tab10"]
    clu2color = {c: cmap(c % 10) for c in clusters}
    colors = df["cluster_K9"].map(clu2color).tolist()

    rng = np.random.default_rng(RANDOM_STATE)
    order = rng.permutation(len(df))
    fig, ax = plt.subplots(figsize=(9, 8))
    _scatter(ax, coords, colors, order)
    ax.set_title(
        "DINOv3 embeddings of resulting clusters",
        fontsize=TITLE_FONTSIZE,
    )
    handles = []
    for c in clusters:
        label = f"cluster {c}"
        # if c in K9_HOLDOUT:
        #     label += "  [held out as val in cluster-disjoint]"
        handles.append(plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=clu2color[c],
            markersize=7, label=label,
        ))
    # 2x the previous 8 pt; not LEGEND_FONTSIZE because this legend has up
    # to 9 entries plus a long held-out note and 20 pt overflows the axes.
    ax.legend(handles=handles, loc="best", frameon=True, fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"  wrote {out_path}")


def render_split(df, coords, split_col: str, title: str,
                 out_path: Path) -> None:
    """Renders the t-SNE colored train (blue) vs val (red) for one split."""
    color_map = {"train": TRAIN_BLUE, "val": VAL_RED, "none": NONE_GREY}
    colors = df[split_col].map(color_map).tolist()

    # Draw train first, then val, then any stragglers, so the minority
    # class sits on top and is not buried.
    idx = df.index.to_numpy()
    draw = np.concatenate([
        idx[df[split_col].to_numpy() == "train"],
        idx[df[split_col].to_numpy() == "val"],
        idx[df[split_col].to_numpy() == "none"],
    ])
    n_tr = int((df[split_col] == "train").sum())
    n_va = int((df[split_col] == "val").sum())

    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(
        coords[draw, 0], coords[draw, 1],
        c=np.asarray(colors)[draw],
        s=8, alpha=0.35, edgecolors="none", rasterized=True,
    )
    _label_tsne_axes(ax)
    ax.set_title(f"{title}", fontsize=TITLE_FONTSIZE)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TRAIN_BLUE,
                   markersize=9, label=f"train (n={n_tr})"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=VAL_RED,
                   markersize=9, label=f"val (n={n_va})"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True,
              fontsize=LEGEND_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"  wrote {out_path}")


def render_all(df: pd.DataFrame, coords: np.ndarray, out_dir: Path) -> None:
    """Renders all five panels into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    render_by_session(df, coords, out_dir / "tsne_frames_by_session.png")
    render_by_cluster(df, coords, out_dir / "tsne_frames_by_cluster_K9.png")
    render_split(
        df, coords, "split_random", "Random Split",
        out_dir / "tsne_frames_split_random.png",
    )
    render_split(
        df, coords, "split_session", "Session-Disjoint Split",
        out_dir / "tsne_frames_split_session_disjoint.png",
    )
    render_split(
        df, coords, "split_cluster", "Cluster-Disjoint Split",
        out_dir / "tsne_frames_split_cluster_disjoint_K9.png",
    )


def _load_cache(path: Path, n_rows: int, force: bool) -> np.ndarray | None:
    """Returns a cached array if it exists and has n_rows rows, else None.

    Args:
        path: .npy cache path.
        n_rows: Expected number of rows (frames).
        force: If True, ignore the cache and return None.

    Returns:
        The loaded array, or None to signal "recompute".
    """
    if force or not path.exists():
        return None
    arr = np.load(path)
    if len(arr) != n_rows:
        print(f"stale cache {path} ({len(arr)} rows != {n_rows}); recomputing")
        return None
    print(f"using cached {path} {arr.shape}")
    return arr


def main() -> None:
    """Enumerate -> embed -> project -> render, with per-stage caching."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None,
                   help="Smoke mode: use only the first N frames, write to "
                        "frame_tsne/smoke/, do not touch the main caches.")
    p.add_argument("--render-only", action="store_true",
                   help="Reuse cached embeddings + coords; only re-render.")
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
    emb_path = out_dir / "frame_embeddings.npy" if smoke else EMB_PATH
    coords_path = out_dir / "frame_tsne_coords.npy" if smoke else COORDS_PATH
    index_path = out_dir / "frame_index.csv" if smoke else INDEX_PATH

    df = enumerate_frames(args.limit)
    df.to_csv(index_path, index=False)
    print(f"wrote {index_path}")

    n = len(df)
    emb = _load_cache(emb_path, n, args.force)
    if emb is None:
        if args.render_only:
            raise SystemExit(
                f"--render-only but no usable embedding cache at {emb_path}"
            )
        print(f"embedding {n} frames on {args.device} ...")
        emb = embed_frames(df["path"].tolist(), args.batch_size, args.device)
        np.save(emb_path, emb)
        print(f"wrote {emb_path} {emb.shape}")

    coords = _load_cache(coords_path, n, args.force)
    if coords is None:
        if args.render_only:
            raise SystemExit(
                f"--render-only but no usable coords cache at {coords_path}"
            )
        coords = project(emb, args.perplexity)
        np.save(coords_path, coords)
        print(f"wrote {coords_path} {coords.shape}")

    render_all(df, coords, out_dir)
    print(f"[done] 5 panels in {out_dir}")


if __name__ == "__main__":
    main()
