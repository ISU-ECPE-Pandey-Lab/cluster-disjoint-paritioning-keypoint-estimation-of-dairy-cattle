"""Per-frame DINOv3 nearest-neighbor cosine between split partitions.

Reports, for each partitioning protocol, how close every frame of one
partition is to the nearest frame of another in DINOv3 embedding space. The
val->train rows are the numbers behind Fig. 7e (plot_split_similarity_
findings, which also imports the loaders below).

For a query partition A and a target partition B, the per-frame statistic is

    s(x) = max_{y in B} cos(x, y)        for each x in A

i.e. the single most similar frame available across the partition boundary --
the "nearest cheat" that inflates a held-out score. We aggregate s over A as
mean and 95th percentile (a leaky split hides in the tail, not the mean).

Partitions:

  train : internal frames labeled 'train' under the protocol
  val   : internal frames labeled 'val' under the protocol
  test  : the external test set (9,954 frames), the same under every protocol

Protocols: Random Split, Session-Disjoint, Cluster-Disjoint.

Ordered directions (6): train->val, val->train, train->test, test->train,
val->test, test->val.

Output:
  results/tables/frame_split_nn_similarity.csv

Typical usage example:

    python -m cowpose.eval.compute_frame_split_nn_similarity
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cowpose import paths
import numpy as np
import pandas as pd

SCENE = paths.SCENE
FRAME_EMB = SCENE / "frame_tsne/frame_embeddings.npy"
FRAME_INDEX = SCENE / "frame_tsne/frame_index.csv"
EXT_EMB = SCENE / "frame_tsne_external/external_embeddings.npy"
COMBINED_INDEX = SCENE / "frame_tsne_external/combined_index.csv"

OUT_CSV = paths.TABLES / "frame_split_nn_similarity.csv"

# (key, display label, frame_index column), in figure order.
PROTOCOLS = [
    ("random", "Random Split", "split_random"),
    ("session", "Session-Disjoint", "split_session"),
    ("cluster", "Cluster-Disjoint", "split_cluster"),
]
DIRECTIONS = [
    ("train", "val"),
    ("val", "train"),
    ("train", "test"),
    ("test", "train"),
    ("val", "test"),
    ("test", "val"),
]
PROTO_KEY = {label: key for key, label, _ in PROTOCOLS}


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Returns mat with each row scaled to unit L2 norm.

    Args:
        mat: Float array of shape (n, d).

    Returns:
        Float32 array of the same shape with unit-norm rows; zero rows are
        left as zeros.
    """
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / np.clip(norms, 1e-12, None)).astype(np.float32)


def load_matrices() -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Loads and L2-normalizes the internal and external frame embeddings.

    Returns:
        Tuple (emb_int, frame_index, emb_ext) where emb_int is
        (n_internal, d), frame_index is the row-aligned index DataFrame, and
        emb_ext is (n_external, d).

    Raises:
        AssertionError: If any embedding matrix is misaligned with its index
            or the two matrices differ in dimensionality.
    """
    emb_int = np.load(FRAME_EMB)
    frame_index = pd.read_csv(FRAME_INDEX, low_memory=False)
    emb_ext = np.load(EXT_EMB)
    combined = pd.read_csv(COMBINED_INDEX, low_memory=False)
    n_ext_rows = int(combined["is_external"].astype(bool).sum())

    assert len(emb_int) == len(frame_index), (
        f"frame_embeddings={len(emb_int)} != frame_index={len(frame_index)}"
    )
    assert len(emb_ext) == n_ext_rows, (
        f"external_embeddings={len(emb_ext)} != is_external rows={n_ext_rows}"
    )
    assert emb_int.shape[1] == emb_ext.shape[1], (
        f"dim mismatch: internal {emb_int.shape[1]} vs external "
        f"{emb_ext.shape[1]}"
    )
    return l2_normalize(emb_int), frame_index, l2_normalize(emb_ext)


def nearest_max_cosine(
    query: np.ndarray, target: np.ndarray, chunk: int
) -> np.ndarray:
    """Computes, for each query row, its max cosine to any target row.

    Both inputs must already be L2-normalized so a dot product is the cosine.
    The query rows are processed in blocks of `chunk` so the largest array
    materialized is (chunk, len(target)).

    Args:
        query: (nq, d) L2-normalized array.
        target: (nt, d) L2-normalized array.
        chunk: Number of query rows per block.

    Returns:
        Float32 array of shape (nq,) of per-query maxima.
    """
    out = np.empty(len(query), dtype=np.float32)
    for i in range(0, len(query), chunk):
        block = query[i:i + chunk] @ target.T
        out[i:i + chunk] = block.max(axis=1)
    return out


def direction_stats(vals: np.ndarray) -> dict[str, float]:
    """Summarizes a per-query nearest-cosine array.

    Args:
        vals: Float array of per-query maxima.

    Returns:
        Dict with n_query, mean, p95, min, max (floats, rounded to 4 dp).
    """
    return {
        "n_query": int(vals.size),
        "mean": round(float(vals.mean()), 4),
        "p95": round(float(np.percentile(vals, 95)), 4),
        "min": round(float(vals.min()), 4),
        "max": round(float(vals.max()), 4),
    }


def build_table(
    emb_int: np.ndarray,
    frame_index: pd.DataFrame,
    emb_ext: np.ndarray,
    chunk: int,
) -> pd.DataFrame:
    """Runs every (protocol, direction) pair and returns the tidy table.

    Args:
        emb_int: L2-normalized internal embeddings.
        frame_index: Row-aligned frame index.
        emb_ext: L2-normalized external test embeddings.
        chunk: Query block size for nearest_max_cosine.

    Returns:
        DataFrame with columns protocol, direction, query_partition,
        target_partition, n_query, mean, p95, min, max.
    """
    rows = []
    for _, label, column in PROTOCOLS:
        labels = frame_index[column].to_numpy()
        parts = {
            "train": emb_int[labels == "train"],
            "val": emb_int[labels == "val"],
            "test": emb_ext,
        }
        print(
            f"[{label}] train={len(parts['train'])} "
            f"val={len(parts['val'])} test={len(parts['test'])}"
        )
        for src, dst in DIRECTIONS:
            stats = direction_stats(
                nearest_max_cosine(parts[src], parts[dst], chunk)
            )
            rows.append({
                "protocol": label,
                "direction": f"{src}->{dst}",
                "query_partition": src,
                "target_partition": dst,
                **stats,
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Builds the table and writes the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--chunk", type=int, default=8192)
    args = parser.parse_args()

    emb_int, frame_index, emb_ext = load_matrices()
    df = build_table(emb_int, frame_index, emb_ext, args.chunk)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
