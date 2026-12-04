"""PCKh@theta evaluation for cow pose, situating against Van Hertem 2024.

A predicted keypoint counts as correct when
  ||pred - gt||_2  <  theta * head_size,
where head_size = distance between Nose (kp 0) and Eye (kp 1) of the same GT
instance. This is a tighter reference segment than Van Hertem's nose-to-
forehead (forehead is not labeled in our 20-kp skeleton), so we report it as
a conservative adaptation; theta values match the conventional MPII grid
{0.1, 0.2, 0.5}.

Evaluates all 3 seeds x 2 models x 3 splits = 18 checkpoints on the
validation set of the split each was trained on.

Output:
  results/pckh_3seed_results.csv  -- one row per (split, model, seed, theta, kp)
"""

import csv
import pathlib

from cowpose import paths
import numpy as np
import yaml

# Dataset config names, resolved with paths.data_yaml() when evaluated.
CROSS_YAML = "cross_session"
RANDOM_YAML = "random"
CLUSTER_YAML = "cluster_disjoint"
OUT_CSV = paths.RESULTS / "pckh_3seed_results.csv"

THETAS = [round(0.02 + 0.02 * i, 2) for i in range(25)]  # 0.02, 0.04, ..., 0.50 dense grid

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

EVAL_SUITES = [
    {
        "eval_split": "cross_session",
        "data_yaml": CROSS_YAML,
        "models": [
            {"tag": "yolov8m_cross_seed1", "seed": 1, "arch": "yolov8m",
             "label": "YOLOv8m cross-session seed1",
             "ckpt": paths.run_checkpoint("w44_yolov8_seed1_crosssession_clean2")},
            {"tag": "yolov8m_cross_seed2", "seed": 2, "arch": "yolov8m",
             "label": "YOLOv8m cross-session seed2",
             "ckpt": paths.run_checkpoint("w45_yolov8_seed2_crosssession_clean")},
            {"tag": "yolov8m_cross_seed3", "seed": 3, "arch": "yolov8m",
             "label": "YOLOv8m cross-session seed3",
             "ckpt": paths.run_checkpoint("w46_yolov8_seed3_crosssession_clean")},
            {"tag": "yolo26m_cross_seed1", "seed": 1, "arch": "yolo26m",
             "label": "YOLO26m cross-session seed1",
             "ckpt": paths.run_checkpoint("w41_yolo26_seed1_crosssession_clean2")},
            {"tag": "yolo26m_cross_seed2", "seed": 2, "arch": "yolo26m",
             "label": "YOLO26m cross-session seed2",
             "ckpt": paths.run_checkpoint("w42_yolo26_seed2_crosssession_clean")},
            {"tag": "yolo26m_cross_seed3", "seed": 3, "arch": "yolo26m",
             "label": "YOLO26m cross-session seed3",
             "ckpt": paths.run_checkpoint("w43_yolo26_seed3_crosssession_clean")},
        ],
    },
    {
        "eval_split": "random",
        "data_yaml": RANDOM_YAML,
        "models": [
            {"tag": "yolov8m_random_seed1", "seed": 1, "arch": "yolov8m",
             "label": "YOLOv8m random-split seed1",
             "ckpt": paths.run_checkpoint("w28_yolov8_seed1_randomsplit")},
            {"tag": "yolov8m_random_seed2", "seed": 2, "arch": "yolov8m",
             "label": "YOLOv8m random-split seed2",
             "ckpt": paths.run_checkpoint("w30_yolov8_seed2_randomsplit")},
            {"tag": "yolov8m_random_seed3", "seed": 3, "arch": "yolov8m",
             "label": "YOLOv8m random-split seed3",
             "ckpt": paths.run_checkpoint("w36_yolov8_seed3_randomsplit")},
            {"tag": "yolo26m_random_seed1", "seed": 1, "arch": "yolo26m",
             "label": "YOLO26m random-split seed1",
             "ckpt": paths.run_checkpoint("w27_yolo26_seed1_randomsplit")},
            {"tag": "yolo26m_random_seed2", "seed": 2, "arch": "yolo26m",
             "label": "YOLO26m random-split seed2",
             "ckpt": paths.run_checkpoint("w29c_yolo26_seed2_randomsplit")},
            {"tag": "yolo26m_random_seed3", "seed": 3, "arch": "yolo26m",
             "label": "YOLO26m random-split seed3",
             "ckpt": paths.run_checkpoint("w31_yolo26_seed3_randomsplit")},
        ],
    },
    {
        "eval_split": "cluster_disjoint",
        "data_yaml": CLUSTER_YAML,
        "models": [
            {"tag": "yolov8m_cluster_seed1", "seed": 1, "arch": "yolov8m",
             "label": "YOLOv8m cluster-disjoint seed1",
             "ckpt": paths.run_checkpoint("w52_yolov8_seed1_clusterdisjoint")},
            {"tag": "yolov8m_cluster_seed2", "seed": 2, "arch": "yolov8m",
             "label": "YOLOv8m cluster-disjoint seed2",
             "ckpt": paths.run_checkpoint("w54_yolov8_seed2_clusterdisjoint")},
            {"tag": "yolov8m_cluster_seed3", "seed": 3, "arch": "yolov8m",
             "label": "YOLOv8m cluster-disjoint seed3",
             "ckpt": paths.run_checkpoint("w56_yolov8_seed3_clusterdisjoint")},
            {"tag": "yolo26m_cluster_seed1", "seed": 1, "arch": "yolo26m",
             "label": "YOLO26m cluster-disjoint seed1",
             "ckpt": paths.run_checkpoint("w51_yolo26_seed1_clusterdisjoint")},
            {"tag": "yolo26m_cluster_seed2", "seed": 2, "arch": "yolo26m",
             "label": "YOLO26m cluster-disjoint seed2",
             "ckpt": paths.run_checkpoint("w53_yolo26_seed2_clusterdisjoint")},
            {"tag": "yolo26m_cluster_seed3", "seed": 3, "arch": "yolo26m",
             "label": "YOLO26m cluster-disjoint seed3",
             "ckpt": paths.run_checkpoint("w55_yolo26_seed3_clusterdisjoint")},
        ],
    },
]


def load_val_images(data_yaml):
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base = pathlib.Path(cfg.get("path", "."))
    val = cfg.get("val", "val")
    if str(val).endswith(".txt"):
        txt = pathlib.Path(val) if pathlib.Path(val).is_absolute() else base / val
        return [pathlib.Path(p.strip()) for p in txt.read_text().splitlines() if p.strip()]
    val_dir = base / val
    return sorted(val_dir.glob("*.png")) + sorted(val_dir.glob("*.jpg"))


def load_gt(img_path):
    """Return list of dicts with 'kps' = [(x_n, y_n, vis), ...] in normalized coords."""
    txt_path = img_path.with_suffix(".txt")
    if not txt_path.exists():
        return None
    instances = []
    for line in txt_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5 + NUM_KP * 3:
            continue
        kps = [(float(parts[5 + i * 3]),
                float(parts[5 + i * 3 + 1]),
                int(parts[5 + i * 3 + 2])) for i in range(NUM_KP)]
        instances.append({"kps": kps})
    return instances or None


def run_inference(model_path, images):
    from ultralytics import YOLO
    model = YOLO(str(model_path))
    out = {}
    for img_path in images:
        res = model(str(img_path), verbose=False)
        if not res or res[0].keypoints is None:
            continue
        kps = res[0].keypoints.xyn.cpu().numpy()
        if kps.shape[0] > 0:
            out[img_path.stem] = kps[0]
    return out


def head_size(gt_kps):
    """nose-eye L2 distance in normalized coords; None if either is not labeled."""
    nx, ny, nv = gt_kps[0]
    ex, ey, ev = gt_kps[1]
    if nv == 0 or ev == 0:
        return None
    d = float(np.hypot(nx - ex, ny - ey))
    return d if d > 1e-6 else None


def evaluate_suite(suite):
    images = load_val_images(paths.data_yaml(suite["data_yaml"]))
    print(f"\n=== EVAL SPLIT: {suite['eval_split']} ({len(images)} images) ===")

    preds = {}
    for spec in suite["models"]:
        print(f"  Inference: {spec['tag']}")
        preds[spec["tag"]] = run_inference(spec["ckpt"], images)
        print(f"    predictions: {len(preds[spec['tag']])}")

    acc = {(spec["tag"], theta, kp): [0, 0]
           for spec in suite["models"] for theta in THETAS for kp in range(NUM_KP)}
    n_frames_used = 0

    for img_path in images:
        gt_inst = load_gt(img_path)
        if not gt_inst:
            continue
        gt = gt_inst[0]
        h = head_size(gt["kps"])
        if h is None:
            continue
        stem = img_path.stem
        used_any = False
        for spec in suite["models"]:
            p = preds[spec["tag"]].get(stem)
            if p is None:
                continue
            used_any = True
            for kp_idx, (gx, gy, gv) in enumerate(gt["kps"]):
                if gv == 0:
                    continue
                d = float(np.hypot(gx - float(p[kp_idx][0]), gy - float(p[kp_idx][1])))
                for theta in THETAS:
                    key = (spec["tag"], theta, kp_idx)
                    acc[key][1] += 1
                    if d < theta * h:
                        acc[key][0] += 1
        if used_any:
            n_frames_used += 1

    print(f"  Frames scored: {n_frames_used}")

    rows = []
    for spec in suite["models"]:
        for theta in THETAS:
            overall_hits = sum(acc[(spec["tag"], theta, k)][0] for k in range(NUM_KP))
            overall_n = sum(acc[(spec["tag"], theta, k)][1] for k in range(NUM_KP))
            base = {
                "eval_split": suite["eval_split"],
                "arch": spec["arch"],
                "seed": spec["seed"],
                "model_tag": spec["tag"],
                "model_label": spec["label"],
                "theta": theta,
            }
            rows.append({**base, "kp_idx": -1, "kp_name": "OVERALL",
                         "n": overall_n,
                         "pckh": overall_hits / overall_n if overall_n else float("nan")})
            for k in range(NUM_KP):
                hits, n = acc[(spec["tag"], theta, k)]
                rows.append({**base, "kp_idx": k, "kp_name": KP_NAMES[k],
                              "n": n,
                              "pckh": hits / n if n else float("nan")})
    return rows, acc


def main():
    all_rows = []
    summaries = []
    for suite in EVAL_SUITES:
        rows, acc = evaluate_suite(suite)
        all_rows.extend(rows)
        for spec in suite["models"]:
            line = {"split": suite["eval_split"], "label": spec["label"]}
            for theta in THETAS:
                hits = sum(acc[(spec["tag"], theta, k)][0] for k in range(NUM_KP))
                n = sum(acc[(spec["tag"], theta, k)][1] for k in range(NUM_KP))
                line[f"@{theta}"] = hits / n if n else float("nan")
            summaries.append(line)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        for r in all_rows:
            r["pckh"] = f"{r['pckh']:.4f}" if isinstance(r["pckh"], float) and not np.isnan(r["pckh"]) else ""
            w.writerow(r)
    print(f"\nWrote {OUT_CSV}")

    print("\n=== OVERALL PCKh SUMMARY ===")
    for s in summaries:
        bits = [f"{s['label']:<48}", f"[{s['split']:<14}]"]
        for theta in THETAS:
            bits.append(f"@{theta}={s[f'@{theta}']:.4f}")
        print("  " + "  ".join(bits))


if __name__ == "__main__":
    main()
