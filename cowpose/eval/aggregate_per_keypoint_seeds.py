"""Aggregate per_keypoint_eval outputs from matched-seed pairings.

--split cross_session (default): reads clean-cohort w41-w46 seed dirs and
writes to crosssession_3seed/.
--split random: reads w27-w36 seed dirs and writes to randomsplit_3seed/.
--split cluster_disjoint: reads w51/w52 (seed1), w53/w54 (seed2),
w55/w56 (seed3) and writes to clusterdisjoint_3seed/.

Writes:
  results/per_keypoint/<OUT_DIR>/per_keypoint_summary.csv
    columns: kp_idx, kp_name, vis_label, n,
             mean_oks_v8, std_oks_v8, mean_oks_v26, std_oks_v26, delta_mean

  results/per_keypoint/<OUT_DIR>/per_keypoint_oks.csv
    union of the per-seed per_keypoint_oks.csv files with a 'seed' column.
"""
from __future__ import annotations

import argparse

from cowpose import paths
import pandas as pd

BASE = paths.RESULTS / "per_keypoint"


SPLIT_CONFIGS = {
    "cross_session": {
        "out_dir": BASE / "crosssession_3seed",
        "seed_dirs": [
            ("seed1", BASE / "seed1_w41_vs_w44"),
            ("seed2", BASE / "seed2_w42_vs_w45"),
            ("seed3", BASE / "seed3_w43_vs_w46"),
        ],
    },
    "random": {
        "out_dir": BASE / "randomsplit_3seed",
        "seed_dirs": [
            ("seed1", BASE / "seed1_w27_vs_w28_random"),
            ("seed2", BASE / "seed2_w29c_vs_w30_random"),
            ("seed3", BASE / "seed3_w31_vs_w36_random"),
        ],
    },
    "cluster_disjoint": {
        "out_dir": BASE / "clusterdisjoint_3seed",
        "seed_dirs": [
            ("seed1", BASE / "seed1_w51_vs_w52_cluster"),
            ("seed2", BASE / "seed2_w53_vs_w54_cluster"),
            ("seed3", BASE / "seed3_w55_vs_w56_cluster"),
        ],
    },
}


def aggregate_summary(SEED_DIRS) -> pd.DataFrame:
    frames = []
    for seed_label, d in SEED_DIRS:
        p = d / "per_keypoint_summary.csv"
        df = pd.read_csv(p)
        df["seed"] = seed_label
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    grouped = all_df.groupby(["kp_idx", "kp_name", "vis_label"], sort=False)
    rows = []
    for (kp_idx, kp_name, vis_label), sub in grouped:
        # Same val set evaluated once per seed; report per-seed instance count,
        # not the sum across seeds (would triple-count identical val frames).
        n_total = int(round(sub["n"].mean()))
        mean_v8 = float(sub["mean_oks_v8"].mean())
        std_v8 = float(sub["mean_oks_v8"].std(ddof=0))
        mean_v26 = float(sub["mean_oks_v26"].mean())
        std_v26 = float(sub["mean_oks_v26"].std(ddof=0))
        rows.append({
            "kp_idx": kp_idx,
            "kp_name": kp_name,
            "vis_label": vis_label,
            "n": n_total,
            "mean_oks_v8": mean_v8,
            "std_oks_v8": std_v8,
            "mean_oks_v26": mean_v26,
            "std_oks_v26": std_v26,
            "delta_mean": mean_v26 - mean_v8,
        })
    out = pd.DataFrame(rows)
    out = out.sort_values(["kp_idx", "vis_label"]).reset_index(drop=True)
    return out


def aggregate_oks(SEED_DIRS) -> pd.DataFrame:
    frames = []
    for seed_label, d in SEED_DIRS:
        p = d / "per_keypoint_oks.csv"
        df = pd.read_csv(p)
        df["seed"] = seed_label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLIT_CONFIGS.keys()),
                    default="cross_session",
                    help="which split's per-seed dirs to aggregate")
    args = ap.parse_args()

    cfg = SPLIT_CONFIGS[args.split]
    out_dir = cfg["out_dir"]
    seed_dirs = [(label, d) for label, d in cfg["seed_dirs"] if d.exists()]
    missing = [str(d) for _, d in cfg["seed_dirs"] if not d.exists()]
    if missing:
        print(f"[--split {args.split}] skipping missing seed dirs: {missing}")
    if not seed_dirs:
        raise SystemExit(f"no per-seed dirs found for --split {args.split}")

    out_dir.mkdir(parents=True, exist_ok=True)

    summary = aggregate_summary(seed_dirs)
    summary_path = out_dir / "per_keypoint_summary.csv"
    summary.to_csv(summary_path, index=False, float_format="%.4f")
    print(f"wrote {len(summary)} rows -> {summary_path}")

    oks = aggregate_oks(seed_dirs)
    oks_path = out_dir / "per_keypoint_oks.csv"
    oks.to_csv(oks_path, index=False, float_format="%.4f")
    print(f"wrote {len(oks):,} rows -> {oks_path}")


if __name__ == "__main__":
    main()
