"""Trains one YOLO-pose cow keypoint model on one partitioning protocol.

Reproduces the 18 manuscript runs (2 backbones x 3 protocols x 3 seeds).
Hyperparameters match the args.yaml of every run in results/training_runs/:
70 epochs, batch 16, 640 px, pose loss weight 6.0, COCO-pretrained weights,
RAM cache, 8 workers. YOLO26m additionally clips gradients to an L2 norm of
1.0 before every optimizer step; YOLOv8m does not, as in the paper.

Horizontal flips are disabled because the dataset configs carry no flip_idx
(all training footage walks left to right).

Typical usage example:

    python train.py --model yolo26m --split cluster_disjoint --seed 1

Output: runs/<model>_<split>_seed<seed>/ (weights/best.pt, results.csv, ...).
"""

import argparse
import os
import random

from cowpose import paths
import numpy as np
import torch
from ultralytics import YOLO

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

EPOCHS = 70
BATCH = 16
IMG_SIZE = 640
POSE_WEIGHT = 6.0
WORKERS = 8
GRAD_CLIP_NORM = {"yolo26m": 1.0, "yolov8m": 0.0}  # 0 disables clipping.


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=paths.ARCHS)
    ap.add_argument("--split", required=True, choices=paths.SPLIT_NAMES)
    ap.add_argument("--seed", required=True, type=int)
    return ap.parse_args()


def seed_everything(seed: int) -> None:
    """Seeds Python, NumPy and PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model_name: str, split: str, seed: int) -> str:
    """Trains one model and returns the path to its best checkpoint."""
    out_dir = paths.run_dir(model_name, split, seed)
    model = YOLO(f"{model_name}-pose.pt")

    norm = GRAD_CLIP_NORM[model_name]
    if norm > 0:
        def clip_gradients(trainer):
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(),
                                           max_norm=norm)
        model.add_callback("on_before_optimizer_step", clip_gradients)

    model.train(
        data=str(paths.data_yaml(split)),
        imgsz=IMG_SIZE,
        batch=BATCH,
        epochs=EPOCHS,
        project=str(out_dir.parent),
        name=out_dir.name,
        workers=WORKERS,
        cache="ram",
        plots=True,
        verbose=True,
        seed=seed,
        pose=POSE_WEIGHT,
        pretrained=True,
    )
    best = out_dir / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best}")
    return str(best)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    train(args.model, args.split, args.seed)


if __name__ == "__main__":
    main()
