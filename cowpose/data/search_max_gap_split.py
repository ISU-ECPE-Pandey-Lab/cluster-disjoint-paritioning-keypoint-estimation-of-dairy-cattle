"""Ranks K=9 cluster hold-out sets by the DINOv3 similarity gap they create.

For each candidate hold-out set H (subset of {0..8}):
  * assign each source_key to its dominant K=9 cluster (majority over its
    preview frames)
  * val := sources whose dominant cluster is in H, train := rest
  * skip if val_frame_fraction not in [MIN_VAL, MAX_VAL]
  * compute session-level mean_val_to_nearest_train_cos on cached embeddings
  * gap = intra_source_baseline - mean_val_to_nearest_train

Prints ranked results and writes results/tables/split_search_gap_<min>_<max>.csv.
The paper holds out the top-ranked set, clusters {2, 6}.

Typical usage example:

    python -m cowpose.data.search_max_gap_split
"""

import argparse
import itertools
import json
import re

from cowpose import paths
import numpy as np
import pandas as pd

CLUSTER_CSV = paths.SCENE / "cluster_labels.csv"
EMB_NPY = paths.SCENE / "embeddings.npy"
INTRA_JSON = paths.SCENE / "intra_source.json"
DATA_ROOT = paths.DATA_ROOT
TABLES_DIR = paths.TABLES


def per_source_frame_count():
    counts = {}
    for split_dir in ("train", "val"):
        for img in (DATA_ROOT / split_dir).glob("*.png"):
            m = re.match(r"(p\d+_t\d+)", img.name)
            if not m:
                continue
            counts.setdefault(m.group(1), 0)
            counts[m.group(1)] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-val", type=float, default=0.10,
                    help="Minimum val-frame fraction (default 0.10)")
    ap.add_argument("--max-val", type=float, default=0.20,
                    help="Maximum val-frame fraction (default 0.20)")
    args = ap.parse_args()
    min_val, max_val = args.min_val, args.max_val
    out_csv = TABLES_DIR / f"split_search_gap_{int(round(min_val*100))}_{int(round(max_val*100))}.csv"

    cl = pd.read_csv(CLUSTER_CSV)
    emb = np.load(EMB_NPY)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    intra_source = json.loads(INTRA_JSON.read_text())[
        "mean_intra_source_cosine"]
    print(f"intra_source_baseline = {intra_source:.4f}")

    session_to_src = dict(zip(cl["session"], cl["source_key"]))
    session_to_idx = {s: i for i, s in enumerate(cl["session"])}
    src_dom_k9 = cl.groupby("source_key")["cluster_K9"].agg(
        lambda s: int(s.mode().iloc[0])
    ).to_dict()

    sess_frames = per_source_frame_count()
    total_frames = sum(sess_frames.values())
    src_frames = {}
    for sess, n in sess_frames.items():
        sk = session_to_src.get(sess)
        if sk is None:
            continue
        src_frames[sk] = src_frames.get(sk, 0) + n
    all_sources = list(src_dom_k9.keys())

    rows = []
    clusters = list(range(9))
    for r in range(1, 9):
        for H in itertools.combinations(clusters, r):
            H = set(H)
            val_sources = [s for s in all_sources if src_dom_k9[s] in H]
            train_sources = [s for s in all_sources if src_dom_k9[s] not in H]
            if not val_sources or not train_sources:
                continue
            val_frames = sum(src_frames.get(s, 0) for s in val_sources)
            frac = val_frames / total_frames
            if frac < min_val or frac > max_val:
                continue

            train_sess = [s for s, sk in session_to_src.items() if sk in set(train_sources)]
            val_sess = [s for s, sk in session_to_src.items() if sk in set(val_sources)]
            E_tr = emb[[session_to_idx[s] for s in train_sess]]
            E_va = emb[[session_to_idx[s] for s in val_sess]]
            if len(E_tr) == 0 or len(E_va) == 0:
                continue
            Kvt = E_va @ E_tr.T
            nearest = Kvt.max(axis=1)
            mean_near = float(nearest.mean())
            p95_near = float(np.percentile(nearest, 95))
            gap = intra_source - mean_near

            rows.append({
                "holdout_K9": ",".join(map(str, sorted(H))),
                "n_holdout_clusters": len(H),
                "n_val_sources": len(val_sources),
                "val_frames": val_frames,
                "val_frame_frac": round(frac, 3),
                "mean_val_to_nearest_train": round(mean_near, 4),
                "p95_val_to_nearest_train": round(p95_near, 4),
                "gap_vs_intra_source": round(gap, 4),
            })

    df = pd.DataFrame(rows).sort_values("gap_vs_intra_source", ascending=False).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nEvaluated {len(df)} valid subsets (val fraction in [{min_val}, {max_val}])")
    print("\nTop 15 by gap_vs_intra_source (larger = more cluster-disjoint):")
    print(df.head(15).to_string(index=False))
    print("\nBottom 5 (smallest gap):")
    print(df.tail(5).to_string(index=False))
    print(f"\nWritten: {out_csv}")


if __name__ == "__main__":
    main()
