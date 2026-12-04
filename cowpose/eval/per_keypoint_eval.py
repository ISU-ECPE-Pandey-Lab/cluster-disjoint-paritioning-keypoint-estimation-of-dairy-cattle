"""
per_keypoint_eval.py

Per-keypoint OKS evaluation comparing YOLO26 vs YOLOv8 pose models.
Breaks down OKS by individual keypoint and stratifies by ground-truth
visibility flag (0=not labeled, 1=occluded, 2=visible).

Usage:
  python -m cowpose.eval.per_keypoint_eval \
    --model26 <run ID, e.g. w41_yolo26_seed1_crosssession_clean2> \
    --model8  <run ID, e.g. w44_yolov8_seed1_crosssession_clean2> \
    --data    cross_session \
    --out     results/per_keypoint/seed1_w41_vs_w44
"""

import argparse
import csv
import pathlib
import re

from cowpose import paths
import numpy as np
import yaml

KP_NAMES = [
    "Nose", "Eye",
    "FarForeFoot", "FarForeFetlock", "FarForeKnee",
    "NearForeFoot", "NearForeFetlock", "NearForeKnee",
    "Withers", "Back", "TuberCoxae", "Tailhead",
    "FarHindHoof", "FarHindFetlock", "FarHindHock",
    "NearHindHoof", "NearHindFetlock", "NearHindHock",
    "Hipjoint", "Ischium",
]
NUM_KP = len(KP_NAMES)
OKS_SIGMA = 0.1
VIS_LABELS = {0: "not_labeled", 1: "occluded", 2: "visible"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model26", required=True, help="YOLO26m run ID or .pt")
    ap.add_argument("--model8", required=True, help="YOLOv8m run ID or .pt")
    ap.add_argument("--data", required=True, help="Config name (random, cross_session, cluster_disjoint, external_test) or YAML path")
    ap.add_argument("--out", default=str(paths.RESULTS / "per_keypoint"))
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    args.model26 = paths.resolve_model(args.model26)
    args.model8 = paths.resolve_model(args.model8)
    args.data = paths.resolve_data(args.data)
    return args


def load_val_images(data_yaml: str) -> list[pathlib.Path]:
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = pathlib.Path(cfg.get("path", "."))
    val = cfg.get("val", "val")

    if str(val).endswith(".txt"):
        txt = pathlib.Path(val) if pathlib.Path(val).is_absolute() else base / val
        return [pathlib.Path(p.strip()) for p in txt.read_text().splitlines() if p.strip()]
    else:
        val_dir = base / val
        return sorted(val_dir.glob("*.png")) + sorted(val_dir.glob("*.jpg"))


def load_gt(img_path: pathlib.Path) -> list[dict] | None:
    txt_path = img_path.with_suffix(".txt")
    if not txt_path.exists():
        return None
    instances = []
    for line in txt_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 65:
            continue
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        kps = [(float(parts[5 + i * 3]), float(parts[5 + i * 3 + 1]), int(parts[5 + i * 3 + 2]))
               for i in range(NUM_KP)]
        instances.append({"bbox": (cx, cy, w, h), "kps": kps})
    return instances or None


def run_inference(model_path: str, images: list[pathlib.Path]) -> dict[str, np.ndarray]:
    from ultralytics import YOLO
    model = YOLO(model_path)
    results_map = {}
    for img_path in images:
        res = model(str(img_path), verbose=False)
        if not res or res[0].keypoints is None:
            continue
        kps = res[0].keypoints.xyn.cpu().numpy()
        if kps.shape[0] > 0:
            results_map[img_path.stem] = kps[0]
    return results_map


def kp_oks(gx, gy, px, py, bbox_area):
    d2 = (gx - px) ** 2 + (gy - py) ** 2
    return float(np.exp(-d2 / (2 * bbox_area * OKS_SIGMA ** 2 + 1e-10)))


def main():
    args = parse_args()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = load_val_images(args.data)
    if args.max_frames > 0:
        images = images[:args.max_frames]
    print(f"Evaluating {len(images)} validation frames...")

    print("Running YOLO26 inference...")
    preds26 = run_inference(args.model26, images)
    print("Running YOLOv8 inference...")
    preds8 = run_inference(args.model8, images)

    # kp_scores[kp_idx][vis_bucket] = {"v26": [...], "v8": [...]}
    kp_scores = {i: {v: {"v26": [], "v8": []} for v in [1, 2]} for i in range(NUM_KP)}
    rows = []

    for img_path in images:
        gt_instances = load_gt(img_path)
        if not gt_instances:
            continue
        gt = gt_instances[0]
        cx, cy, w, h = gt["bbox"]
        bbox_area = w * h
        stem = img_path.stem
        session = (re.match(r"(p\d+_t\d+)", stem) or re.match(r"(.+)", stem)).group(1)

        p26 = preds26.get(stem)
        p8 = preds8.get(stem)
        if p26 is None and p8 is None:
            continue

        for kp_idx, (gx, gy, gv) in enumerate(gt["kps"]):
            if gv == 0:
                continue

            o26 = kp_oks(gx, gy, float(p26[kp_idx][0]), float(p26[kp_idx][1]), bbox_area) if p26 is not None else float("nan")
            o8 = kp_oks(gx, gy, float(p8[kp_idx][0]), float(p8[kp_idx][1]), bbox_area) if p8 is not None else float("nan")

            rows.append({
                "session": session, "frame": stem,
                "kp_idx": kp_idx, "kp_name": KP_NAMES[kp_idx],
                "vis_bucket": gv, "vis_label": VIS_LABELS[gv],
                "oks_v26": f"{o26:.4f}" if not np.isnan(o26) else "",
                "oks_v8": f"{o8:.4f}" if not np.isnan(o8) else "",
            })

            if gv in kp_scores[kp_idx]:
                if not np.isnan(o26):
                    kp_scores[kp_idx][gv]["v26"].append(o26)
                if not np.isnan(o8):
                    kp_scores[kp_idx][gv]["v8"].append(o8)

    # Write per-frame CSV
    frame_csv = out_dir / "per_keypoint_oks.csv"
    with open(frame_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session", "frame", "kp_idx", "kp_name",
                                           "vis_bucket", "vis_label", "oks_v26", "oks_v8"])
        w.writeheader()
        w.writerows(rows)
    print(f"Per-frame CSV: {frame_csv}")

    # Write aggregate summary
    summary_csv = out_dir / "per_keypoint_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kp_idx", "kp_name", "vis_label",
                                           "n", "mean_oks_v26", "mean_oks_v8", "delta"])
        w.writeheader()
        for kp_idx in range(NUM_KP):
            for vis in [2, 1]:
                v26_vals = kp_scores[kp_idx][vis]["v26"]
                v8_vals = kp_scores[kp_idx][vis]["v8"]
                n = max(len(v26_vals), len(v8_vals))
                if n == 0:
                    continue
                m26 = np.mean(v26_vals) if v26_vals else float("nan")
                m8 = np.mean(v8_vals) if v8_vals else float("nan")
                delta = m26 - m8 if not (np.isnan(m26) or np.isnan(m8)) else float("nan")
                w.writerow({
                    "kp_idx": kp_idx, "kp_name": KP_NAMES[kp_idx],
                    "vis_label": VIS_LABELS[vis], "n": n,
                    "mean_oks_v26": f"{m26:.4f}",
                    "mean_oks_v8": f"{m8:.4f}",
                    "delta": f"{delta:+.4f}" if not np.isnan(delta) else "",
                })
    print(f"Summary CSV: {summary_csv}")

    # Console table
    print(f"\n{'Keypoint':<20} {'vis':<10} {'n':>6} {'OKS-v26':>9} {'OKS-v8':>9} {'delta':>8}")
    print("-" * 65)
    for kp_idx in range(NUM_KP):
        for vis in [2, 1]:
            v26_vals = kp_scores[kp_idx][vis]["v26"]
            v8_vals = kp_scores[kp_idx][vis]["v8"]
            n = max(len(v26_vals), len(v8_vals))
            if n == 0:
                continue
            m26 = np.mean(v26_vals) if v26_vals else float("nan")
            m8 = np.mean(v8_vals) if v8_vals else float("nan")
            delta = m26 - m8 if not (np.isnan(m26) or np.isnan(m8)) else float("nan")
            d_str = f"{delta:+.3f}" if not np.isnan(delta) else "   n/a"
            print(f"{KP_NAMES[kp_idx]:<20} {VIS_LABELS[vis]:<10} {n:>6} "
                  f"{m26:>9.3f} {m8:>9.3f} {d_str:>8}")


if __name__ == "__main__":
    main()
