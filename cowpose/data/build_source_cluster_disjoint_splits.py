"""Builds the cluster-disjoint split from the DINOv3 clusters.

Each source video is assigned to its dominant K=9 cluster (majority vote over
its sessions). Every source whose cluster is held out goes to validation, so
no source video straddles the split. The held-out clusters are the top row of
search_max_gap_split's ranking unless --holdout is given; in the paper they
are clusters 2 and 6.

Outputs:
  configs/splits/{train,val}_cluster_disjoint_K9.txt  (paths relative to the
      dataset root, read by training)
  results/tables/split_manifest_cluster_disjoint_K9.csv  (one row per source)

Typical usage example:

    python -m cowpose.data.build_source_cluster_disjoint_splits
    python -m cowpose.data.build_source_cluster_disjoint_splits --holdout 2,6
"""

import argparse
import pathlib
import re

from cowpose import paths
import pandas as pd

CLUSTER_CSV = paths.SCENE / "cluster_labels.csv"
SEARCH_CSV = paths.TABLES / "split_search_gap_10_20.csv"


def best_holdout() -> set[int]:
    """Returns the held-out clusters ranked first by search_max_gap_split."""
    top = pd.read_csv(SEARCH_CSV, dtype=str).iloc[0]["holdout_K9"]
    return {int(c) for c in top.split(",")}


def list_frames(root: pathlib.Path, sess2src: dict[str, str]) -> pd.DataFrame:
    """Returns one row per image: relative path, session, source video."""
    rows = []
    for folder in ("train", "val"):
        for img in sorted((root / folder).glob("*.png")):
            session = re.match(r"(p\d+_t\d+)", img.name).group(1)
            if session in sess2src:
                rows.append({"path": img.relative_to(root).as_posix(),
                             "session": session,
                             "source_key": sess2src[session]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--holdout", help="comma-separated K=9 cluster IDs "
                    f"(default: top row of {SEARCH_CSV.name})")
    ap.add_argument("--out", type=pathlib.Path, default=paths.SPLITS)
    args = ap.parse_args()
    holdout = ({int(c) for c in args.holdout.split(",")} if args.holdout
               else best_holdout())

    cl = pd.read_csv(CLUSTER_CSV)
    dominant = cl.groupby("source_key")["cluster_K9"].agg(
        lambda s: int(s.mode().iloc[0]))
    val_sources = set(dominant[dominant.isin(holdout)].index)

    df = list_frames(paths.DATA_ROOT,
                     dict(zip(cl["session"], cl["source_key"])))
    df["split"] = df["source_key"].isin(val_sources).map(
        {True: "val", False: "train"})
    df["cluster_K9"] = df["source_key"].map(dominant)

    args.out.mkdir(parents=True, exist_ok=True)
    for split, part in df.groupby("split"):
        out = args.out / f"{split}_cluster_disjoint_K9.txt"
        out.write_text("".join(f"{p}\n" for p in sorted(part["path"])))
        print(f"{split}: {part['source_key'].nunique()} sources, "
              f"{len(part)} frames ({100 * len(part) / len(df):.1f}%) -> {out}")

    manifest = (df.groupby(["source_key", "split", "cluster_K9"])
                .agg(n_frames=("path", "size"),
                     n_sessions=("session", "nunique"))
                .reset_index())
    manifest.to_csv(paths.TABLES / "split_manifest_cluster_disjoint_K9.csv",
                    index=False)
    print(f"held-out clusters: {sorted(holdout)}")


if __name__ == "__main__":
    main()
