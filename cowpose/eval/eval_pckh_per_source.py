"""Builds a per-source-video PCKh and occlusion table for the external test set.

For each of the 42 held-out source videos this writes one row that pairs the
annotation difficulty of the video (what fraction of each anatomical group is
occluded or out of frame in the ground truth) with the localization accuracy a
trained YOLO26m pose model reaches on it (PCKh at theta 0.2 and 0.5, using the
nose-eye segment as the head reference). PCKh is reported for all three training
split regimes (random, session-disjoint, cluster-disjoint), each averaged over
three seeds.

PCKh is scored exactly as cowpose/eval/eval_pckh.py does it, so the pooled TOTAL row
is comparable to results/pckh_3seed_results.csv: per frame the first ground
truth instance is compared against the single highest-confidence predicted pose,
with no instance matching, and the frame is skipped when the model returns no
pose or the first instance has no labeled nose or eye. On the multi-cow sources
(IMG_3894, IMG_5659, IMG_2993, IMG_3918) the first instance and the top
prediction are often different animals, so their per-video PCKh is noisier than
the single-cow sources; frames_scored_<regime> reports how many frames actually
contributed. The occlusion columns are computed over every annotated instance,
not just the first.

Per-checkpoint predictions are cached under
work/pckh_per_source_cache/ so re-running to adjust columns is cheap.

Typical usage example:

    python -m cowpose.eval.eval_pckh_per_source --regimes random --limit 200
    python -m cowpose.eval.eval_pckh_per_source --backbone yolov8
"""

from __future__ import annotations

import argparse
import collections
from collections.abc import Iterable, Mapping, Sequence
import pathlib

# eval_external_test defines the source grouping used by the pose mAP figures;
# reuse it so this table lines up row for row with those.
from cowpose import paths
from cowpose.eval import eval_external_test as ext
import numpy as np
import pandas as pd
import yaml

CACHE_DIR = paths.WORK / "pckh_per_source_cache"

def _out_paths(backbone: str) -> tuple[pathlib.Path, pathlib.Path,
                                       pathlib.Path]:
    """Returns (xlsx, wide csv, per-seed csv) output paths for a backbone."""
    suffix = "" if backbone == "yolo26" else f"_{backbone}"
    base = paths.RESULTS
    return (
        base / f"external_test_pckh_per_source{suffix}.xlsx",
        base / f"external_test_pckh_per_source{suffix}.csv",
        base / f"external_test_pckh_per_source_perseed{suffix}.csv",
    )

# Canonical 20-keypoint order, duplicated here (as in eval_pckh.py) to keep
# this script standalone.
KP_NAMES = (
    "Nose", "Eye",
    "FarForeFoot", "FarForeFetlock", "FarForeKnee",
    "NearForeFoot", "NearForeFetlock", "NearForeKnee",
    "Withers", "Back", "TuberCoxae", "Tailhead",
    "FarHindHoof", "FarHindFetlock", "FarHindHock",
    "NearHindHoof", "NearHindFetlock", "NearHindHock",
    "Hipjoint", "Ischium",
)
NUM_KP = len(KP_NAMES)

# The 7 fine anatomical groups, copied from the per-keypoint PCKh figure.
# "Head" doubles as the requested per-video Head column.
GROUPS: dict[str, tuple[int, ...]] = {
    "head": (0, 1),
    "far_fore_limb": (2, 3, 4),
    "near_fore_limb": (5, 6, 7),
    "back": (8, 9, 10, 11),
    "far_hind_limb": (12, 13, 14),
    "near_hind_limb": (15, 16, 17),
    "pelvis": (18, 19),
}

THETAS = (0.2, 0.5)

REGIME_RUNS: dict[str, tuple[str, ...]] = {
    "random": (
        "w27_yolo26_seed1_randomsplit",
        "w29c_yolo26_seed2_randomsplit",
        "w31_yolo26_seed3_randomsplit",
    ),
    "session": (
        "w41_yolo26_seed1_crosssession_clean2",
        "w42_yolo26_seed2_crosssession_clean",
        "w43_yolo26_seed3_crosssession_clean",
    ),
    "cluster": (
        "w51_yolo26_seed1_clusterdisjoint",
        "w53_yolo26_seed2_clusterdisjoint",
        "w55_yolo26_seed3_clusterdisjoint",
    ),
}

REGIME_RUNS_YOLOV8: dict[str, tuple[str, ...]] = {
    "random": (
        "w28_yolov8_seed1_randomsplit",
        "w30_yolov8_seed2_randomsplit",
        "w36_yolov8_seed3_randomsplit",
    ),
    "session": (
        "w44_yolov8_seed1_crosssession_clean2",
        "w45_yolov8_seed2_crosssession_clean",
        "w46_yolov8_seed3_crosssession_clean",
    ),
    "cluster": (
        "w52_yolov8_seed1_clusterdisjoint",
        "w54_yolov8_seed2_clusterdisjoint",
        "w56_yolov8_seed3_clusterdisjoint",
    ),
}

REGIME_RUNS_BY_BACKBONE: dict[str, dict[str, tuple[str, ...]]] = {
    "yolo26": REGIME_RUNS,
    "yolov8": REGIME_RUNS_YOLOV8,
}


def source_groups() -> dict[str, list[pathlib.Path]]:
    """Returns the kept external-test images bucketed by source video."""
    base = yaml.safe_load(ext.DATA_YAML.read_text())
    split_dir = pathlib.Path(base["path"]) / base["test"]
    return ext.group_by_source(split_dir, ext.load_sources(ext.SELECTION))


def load_gt(txt_path: pathlib.Path) -> list[np.ndarray]:
    """Reads every instance row of a YOLO-pose label file.

    Args:
        txt_path: Path to the label file beside an image.

    Returns:
        One array per instance, shape (NUM_KP, 3), columns x, y, visibility, all
        normalized. The list is in file order, matching eval_pckh.py, so the
        first element is the instance PCKh scores against.
    """
    if not txt_path.exists():
        return []
    out = []
    for line in txt_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5 + NUM_KP * 3:
            continue
        kps = np.array(
            [
                (
                    float(parts[5 + i * 3]),
                    float(parts[5 + i * 3 + 1]),
                    float(parts[5 + i * 3 + 2]),
                )
                for i in range(NUM_KP)
            ],
            dtype=np.float64,
        )
        out.append(kps)
    return out


def head_size(gt: np.ndarray) -> float | None:
    """Returns the normalized nose-eye distance, or None if either is unlabeled.

    Args:
        gt: One instance array from load_gt.
    """
    nose, eye = gt[0], gt[1]
    if nose[2] == 0 or eye[2] == 0:
        return None
    dist = float(np.hypot(nose[0] - eye[0], nose[1] - eye[1]))
    return dist if dist > 1e-6 else None


def _checkpoint(run: str, backbone: str) -> pathlib.Path:
    """Returns the best-weights path for a run, or raises if missing."""
    del backbone  # Checkpoints are located by run ID alone.
    path = paths.run_checkpoint(run)
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    return path


def collect_predictions(
    run: str,
    backbone: str,
    groups: Mapping[str, Sequence[pathlib.Path]],
    use_cache: bool,
    limit: int | None,
) -> dict[str, np.ndarray]:
    """Runs or loads cached top-pose predictions for one checkpoint.

    Only the single highest-confidence pose per frame is kept, matching
    eval_pckh.py. Frames where the model returns nothing are simply absent from
    the result.

    Args:
        run: Run ID (a key of paths.PAPER_RUNS).
        backbone: "yolo26" or "yolov8".
        groups: Source key to image paths.
        use_cache: Whether to read and write the per-run npz cache.
        limit: If set, only the first N images of each source are predicted and
            the cache is neither read nor written.

    Returns:
        A mapping of image stem to the top predicted pose, shape (NUM_KP, 2),
        normalized.
    """
    cache_path = CACHE_DIR / f"{run}.first.npz"
    if use_cache and limit is None and cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}

    # Deferred: importing ultralytics pulls in torch, ~4 s, not needed when the
    # cache is warm.
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    model = YOLO(str(_checkpoint(run, backbone)))
    preds: dict[str, np.ndarray] = {}
    images = [
        img
        for paths in groups.values()
        for img in (paths[:limit] if limit else paths)
    ]
    for idx, img in enumerate(images, start=1):
        result = model.predict(str(img), verbose=False)[0]
        if result.keypoints is not None and result.keypoints.xyn.shape[0] > 0:
            preds[img.stem] = (
                result.keypoints.xyn[0].cpu().numpy().astype(np.float32)
            )
        if idx % 500 == 0:
            print(f"    {run}: {idx}/{len(images)} frames", flush=True)

    if limit is None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **preds)
    return preds


def occlusion_row(images: Iterable[pathlib.Path]) -> dict[str, float]:
    """Tallies not-clearly-visible keypoint share per anatomical group.

    A keypoint slot counts as not clearly visible when its ground-truth
    visibility flag is 0 (out of frame or unlabeled) or 1 (labeled but
    occluded). Every annotated instance in the video is counted, not just the
    one PCKh scores.

    Args:
        images: The image paths for one source video.

    Returns:
        n_frames, n_instances, and one notvis_pct_<group> per group.
    """
    n_frames = 0
    instances: list[np.ndarray] = []
    for img in images:
        n_frames += 1
        instances.extend(load_gt(img.with_suffix(".txt")))

    row: dict[str, float] = {
        "n_frames": float(n_frames),
        "n_instances": float(len(instances)),
    }
    vis = (
        np.stack([inst[:, 2] for inst in instances])
        if instances
        else np.zeros((0, NUM_KP))
    )
    for name, idxs in GROUPS.items():
        if vis.shape[0] == 0:
            row[f"notvis_pct_{name}"] = float("nan")
            continue
        block = vis[:, list(idxs)]
        row[f"notvis_pct_{name}"] = 100.0 * float((block < 2).mean())
    return row


def score_source(
    images: Sequence[pathlib.Path], preds: Mapping[str, np.ndarray]
) -> dict[str, list[int]]:
    """Accumulates PCKh hit counts for one checkpoint on one source video.

    Scored the eval_pckh.py way: first ground-truth instance against the top
    predicted pose, keypoints with visibility 0 skipped, frame skipped when
    there is no prediction or the first instance has no nose or eye.

    Args:
        images: The source's image paths.
        preds: Stem to top predicted pose for this checkpoint.

    Returns:
        Keys "theta_<t>_kp_<k>" -> [hits, n] for each theta and keypoint, plus
        "frames_scored" -> [count, 0].
    """
    acc: dict[str, list[int]] = {
        f"theta_{t}_kp_{k}": [0, 0] for t in THETAS for k in range(NUM_KP)
    }
    frames_scored = 0

    for img in images:
        gts = load_gt(img.with_suffix(".txt"))
        if not gts:
            continue
        gt = gts[0]
        hsize = head_size(gt)
        if hsize is None:
            continue
        pred_xy = preds.get(img.stem)
        if pred_xy is None:
            continue
        frames_scored += 1
        for k in range(NUM_KP):
            if gt[k, 2] == 0:
                continue
            dist = float(
                np.hypot(gt[k, 0] - pred_xy[k, 0], gt[k, 1] - pred_xy[k, 1])
            )
            for theta in THETAS:
                slot = acc[f"theta_{theta}_kp_{k}"]
                slot[1] += 1
                if dist < theta * hsize:
                    slot[0] += 1

    acc["frames_scored"] = [frames_scored, 0]
    return acc


def _pckh(acc: Mapping[str, Sequence[int]], theta: float) -> float:
    """Returns pooled-over-keypoints PCKh for one accumulator and theta."""
    hits = sum(acc[f"theta_{theta}_kp_{k}"][0] for k in range(NUM_KP))
    total = sum(acc[f"theta_{theta}_kp_{k}"][1] for k in range(NUM_KP))
    return hits / total if total else float("nan")


def perseed_rows(
    source: str,
    regime: str,
    seed: int,
    acc: Mapping[str, Sequence[int]],
) -> list[dict[str, object]]:
    """Expands one accumulator into long-form rows for the per-seed CSV."""
    rows: list[dict[str, object]] = []
    for theta in THETAS:
        rows.append(
            {
                "source": source,
                "regime": regime,
                "seed": seed,
                "theta": theta,
                "kp_idx": -1,
                "kp_name": "OVERALL",
                "n": sum(
                    acc[f"theta_{theta}_kp_{k}"][1] for k in range(NUM_KP)
                ),
                "pckh": _pckh(acc, theta),
            }
        )
        for k in range(NUM_KP):
            hits, total = acc[f"theta_{theta}_kp_{k}"]
            rows.append(
                {
                    "source": source,
                    "regime": regime,
                    "seed": seed,
                    "theta": theta,
                    "kp_idx": k,
                    "kp_name": KP_NAMES[k],
                    "n": total,
                    "pckh": hits / total if total else float("nan"),
                }
            )
    return rows


def _short(source: str) -> str:
    """Trims the p9:: / p9::OTHER:: prefix from a source key for display."""
    return source.replace("p9::OTHER::", "").replace("p9::", "")


def build_tables(
    groups: Mapping[str, list[pathlib.Path]],
    regimes: Sequence[str],
    backbone: str,
    use_cache: bool,
    limit: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs every checkpoint and assembles the wide and long tables.

    Args:
        groups: Source key to image paths.
        regimes: Which of random, session, cluster to score.
        backbone: "yolo26" or "yolov8".
        use_cache: Whether to use the per-run prediction cache.
        limit: Optional per-source image cap for smoke runs.

    Returns:
        The wide per-source table and the long per-seed table.
    """
    occ = {src: occlusion_row(imgs) for src, imgs in groups.items()}
    # acc_by[regime][seed][source] -> accumulator
    acc_by: dict[str, dict[int, dict[str, dict]]] = collections.defaultdict(
        dict
    )
    perseed: list[dict[str, object]] = []
    regime_runs = REGIME_RUNS_BY_BACKBONE[backbone]

    for regime in regimes:
        for seed, run in enumerate(regime_runs[regime], start=1):
            print(f"[{regime} seed {seed}] {run}", flush=True)
            preds = collect_predictions(run, backbone, groups, use_cache, limit)
            acc_by[regime][seed] = {}
            for src, imgs in groups.items():
                subset = imgs[:limit] if limit else imgs
                acc = score_source(subset, preds)
                acc_by[regime][seed][src] = acc
                perseed.extend(perseed_rows(_short(src), regime, seed, acc))

    wide = _wide_table(groups, occ, acc_by, regimes, limit)
    return wide, pd.DataFrame(perseed)


def _regime_cells(
    seed_accs: Mapping[int, Mapping[str, dict]], sources: Sequence[str]
) -> dict[str, float]:
    """Averages PCKh and frame coverage over seeds for one regime.

    Args:
        seed_accs: seed -> source -> accumulator for one regime.
        sources: Source keys to pool for the TOTAL row; a single-element
            sequence yields that source's own cells.

    Returns:
        pckh05, pckh02, and frames_scored, each a seed-mean.
    """
    pckh05, pckh02, scored = [], [], []
    for accs in seed_accs.values():
        pooled = collections.defaultdict(lambda: [0, 0])
        for src in sources:
            for key, (hits, total) in accs[src].items():
                pooled[key][0] += hits
                pooled[key][1] += total
        pckh05.append(_pckh(pooled, 0.5))
        pckh02.append(_pckh(pooled, 0.2))
        scored.append(pooled["frames_scored"][0])
    return {
        "pckh05": float(np.nanmean(pckh05)),
        "pckh02": float(np.nanmean(pckh02)),
        "frames_scored": float(np.mean(scored)),
    }


def _wide_table(
    groups: Mapping[str, list[pathlib.Path]],
    occ: Mapping[str, dict[str, float]],
    acc_by: Mapping[str, Mapping[int, Mapping[str, dict]]],
    regimes: Sequence[str],
    limit: int | None,
) -> pd.DataFrame:
    """Assembles the 26-row plus TOTAL wide table."""
    all_sources = list(groups)
    rows: list[dict[str, object]] = []
    for src in all_sources + ["TOTAL"]:
        pool = all_sources if src == "TOTAL" else [src]
        if src == "TOTAL":
            base: dict[str, object] = {
                "source": "TOTAL",
                "n_frames": sum(occ[s]["n_frames"] for s in all_sources),
                "n_instances": sum(occ[s]["n_instances"] for s in all_sources),
            }
            for name in GROUPS:
                vals, weights = [], []
                for s in all_sources:
                    val = occ[s][f"notvis_pct_{name}"]
                    if not np.isnan(val):
                        vals.append(val * occ[s]["n_instances"])
                        weights.append(occ[s]["n_instances"])
                base[f"notvis_pct_{name}"] = (
                    sum(vals) / sum(weights) if weights else float("nan")
                )
        else:
            base = {"source": _short(src), **occ[src]}
        for regime in regimes:
            cells = _regime_cells(acc_by[regime], pool)
            base[f"pckh05_{regime}"] = cells["pckh05"]
            base[f"pckh02_{regime}"] = cells["pckh02"]
            base[f"frames_scored_{regime}"] = cells["frames_scored"]
        rows.append(base)

    frame = pd.DataFrame(rows)
    body = frame[frame["source"] != "TOTAL"].sort_values(
        "n_frames", ascending=False
    )
    total = frame[frame["source"] == "TOTAL"]
    ordered = pd.concat([body, total], ignore_index=True)

    cols = ["source", "n_frames", "n_instances"]
    cols += [f"notvis_pct_{name}" for name in GROUPS]
    for regime in regimes:
        cols += [f"pckh05_{regime}", f"pckh02_{regime}"]
    cols += [f"frames_scored_{regime}" for regime in regimes]
    ordered = ordered[cols]
    for col in ["n_frames", "n_instances"] + [
        f"frames_scored_{regime}" for regime in regimes
    ]:
        ordered[col] = ordered[col].round().astype(int)
    if limit is not None:
        print("NOTE: --limit was set; PCKh columns are from a subset.")
    return ordered.round(4)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-source-video PCKh and occlusion table"
    )
    parser.add_argument(
        "--regimes",
        nargs="*",
        default=list(REGIME_RUNS),
        choices=list(REGIME_RUNS),
        help="Split regimes to score (default: all three)",
    )
    parser.add_argument(
        "--backbone",
        choices=list(REGIME_RUNS_BY_BACKBONE),
        default="yolo26",
        help="Which backbone's checkpoints to score (default: yolo26)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore and overwrite the per-checkpoint prediction cache",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Score only the first N images per source (smoke run)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    groups = source_groups()
    print(f"{len(groups)} source videos, "
          f"{sum(len(v) for v in groups.values())} frames")

    wide, perseed = build_tables(
        groups, args.regimes, args.backbone,
        use_cache=not args.no_cache, limit=args.limit
    )

    out_xlsx, out_csv, out_perseed_csv = _out_paths(args.backbone)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out_csv, index=False)
    perseed.to_csv(out_perseed_csv, index=False)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        wide.to_excel(writer, sheet_name="by_source", index=False)

    print(wide.to_string(index=False))
    print(f"\nWrote {out_xlsx}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_perseed_csv}")


if __name__ == "__main__":
    main()
