"""Near- versus far-side limb OKS by visibility (Fig. 12).

Reads the per-frame, per-keypoint OKS table written by
aggregate_per_keypoint_seeds and averages it for the six bilateral limb
keypoints (fore foot, fetlock and knee; hind hoof, fetlock and hock), split
by side (near or far from the camera) and visibility. Each mean is taken per
seed first; the CSV reports the mean and SD over the three seeds.

Typical usage example:

    python -m cowpose.eval.far_near_oks \\
        --in results/per_keypoint/crosssession_3seed/per_keypoint_oks.csv \\
        --out results/far_vs_near_oks.csv
"""

import argparse
import pathlib

import pandas as pd

# (pair label, near-side keypoint, far-side keypoint).
LIMB_PAIRS = [
    ("ForeFoot", "NearForeFoot", "FarForeFoot"),
    ("ForeFetlock", "NearForeFetlock", "FarForeFetlock"),
    ("ForeKnee", "NearForeKnee", "FarForeKnee"),
    ("HindHoof", "NearHindHoof", "FarHindHoof"),
    ("HindFetlock", "NearHindFetlock", "FarHindFetlock"),
    ("HindHock", "NearHindHock", "FarHindHock"),
]


def seed_stats(sub: pd.DataFrame) -> dict:
    """Returns per-seed mean OKS, averaged over seeds, for both backbones."""
    per_seed = sub.groupby("seed")[["oks_v8", "oks_v26"]].mean()
    return {
        "n": int(round(len(sub) / sub["seed"].nunique())),
        "mean_oks_v8": float(per_seed["oks_v8"].mean()),
        "std_oks_v8": float(per_seed["oks_v8"].std(ddof=0)),
        "mean_oks_v26": float(per_seed["oks_v26"].mean()),
        "std_oks_v26": float(per_seed["oks_v26"].std(ddof=0)),
    }


def far_near_table(df: pd.DataFrame) -> pd.DataFrame:
    """Returns one row per (limb pair, side, visibility)."""
    rows = []
    for pair, near, far in LIMB_PAIRS:
        for side, kp_name in (("near", near), ("far", far)):
            for vis, sub in df[df["kp_name"] == kp_name].groupby("vis_label"):
                rows.append({"kp_pair": pair, "side": side, "vis_label": vis,
                             **seed_stats(sub)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="in_path", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()

    table = far_near_table(pd.read_csv(args.in_path))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(f"wrote {len(table)} rows -> {args.out}")


if __name__ == "__main__":
    main()
