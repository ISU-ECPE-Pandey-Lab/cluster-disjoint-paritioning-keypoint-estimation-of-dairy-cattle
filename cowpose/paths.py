"""Filesystem layout for the release.

Every script resolves its inputs and outputs through the constants below, so
the only thing a user needs to change is where the datasets live. Each
location can be overridden with an environment variable; the defaults keep
everything inside this repository.

    COWPOSE_DATA       cleaned train/val dataset (YOLO-pose layout)
    COWPOSE_RAW        uncleaned dataset written by the CVAT export
    COWPOSE_EXTERNAL   external (unseen) test set, IVD + OVD
    COWPOSE_RUNS       training runs (one folder per model/split/seed)
    COWPOSE_WORK       caches: DINOv3 embeddings, t-SNE coordinates, previews
"""

import os
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _env_path(name: str, default: pathlib.Path) -> pathlib.Path:
    """Returns $name as a path, or `default` when the variable is unset."""
    value = os.environ.get(name)
    return pathlib.Path(value).expanduser().resolve() if value else default


DATA_ROOT = _env_path("COWPOSE_DATA", ROOT / "datasets" / "cow_pose")
RAW_ROOT = _env_path("COWPOSE_RAW", ROOT / "datasets" / "cow_pose_raw")
EXTERNAL_ROOT = _env_path(
    "COWPOSE_EXTERNAL", ROOT / "datasets" / "cow_pose_external_test")
RUNS = _env_path("COWPOSE_RUNS", ROOT / "runs")
WORK = _env_path("COWPOSE_WORK", ROOT / "work")

CONFIGS = ROOT / "configs"
DATA_CONFIGS = CONFIGS / "data"
SPLITS = CONFIGS / "splits"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures" / "output"

SCENE = WORK / "scene_clustering"
PREVIEWS = WORK / "session_previews"

SPLIT_NAMES = ("random", "cross_session", "cluster_disjoint")
ARCHS = ("yolov8m", "yolo26m")


def run_dir(arch: str, split: str, seed: int) -> pathlib.Path:
    """Returns the training-run folder for one (backbone, split, seed)."""
    return RUNS / f"{arch}_{split}_seed{seed}"


def checkpoint(arch: str, split: str, seed: int) -> pathlib.Path:
    """Returns the best checkpoint written by train.py for one run."""
    return run_dir(arch, split, seed) / "weights" / "best.pt"


# Run IDs used in results/ and in the manuscript, mapped to the
# (backbone, split, seed) folder that train.py writes for that run.
PAPER_RUNS = {
    "w28_yolov8_seed1_randomsplit": ("yolov8m", "random", 1),
    "w30_yolov8_seed2_randomsplit": ("yolov8m", "random", 2),
    "w36_yolov8_seed3_randomsplit": ("yolov8m", "random", 3),
    "w27_yolo26_seed1_randomsplit": ("yolo26m", "random", 1),
    "w29c_yolo26_seed2_randomsplit": ("yolo26m", "random", 2),
    "w31_yolo26_seed3_randomsplit": ("yolo26m", "random", 3),
    "w44_yolov8_seed1_crosssession_clean2": ("yolov8m", "cross_session", 1),
    "w45_yolov8_seed2_crosssession_clean": ("yolov8m", "cross_session", 2),
    "w46_yolov8_seed3_crosssession_clean": ("yolov8m", "cross_session", 3),
    "w41_yolo26_seed1_crosssession_clean2": ("yolo26m", "cross_session", 1),
    "w42_yolo26_seed2_crosssession_clean": ("yolo26m", "cross_session", 2),
    "w43_yolo26_seed3_crosssession_clean": ("yolo26m", "cross_session", 3),
    "w52_yolov8_seed1_clusterdisjoint": ("yolov8m", "cluster_disjoint", 1),
    "w54_yolov8_seed2_clusterdisjoint": ("yolov8m", "cluster_disjoint", 2),
    "w56_yolov8_seed3_clusterdisjoint": ("yolov8m", "cluster_disjoint", 3),
    "w51_yolo26_seed1_clusterdisjoint": ("yolo26m", "cluster_disjoint", 1),
    "w53_yolo26_seed2_clusterdisjoint": ("yolo26m", "cluster_disjoint", 2),
    "w55_yolo26_seed3_clusterdisjoint": ("yolo26m", "cluster_disjoint", 3),
}


def run_checkpoint(run_id: str) -> pathlib.Path:
    """Returns the best checkpoint for a manuscript run ID."""
    return checkpoint(*PAPER_RUNS[run_id])


def data_yaml(name: str) -> pathlib.Path:
    """Writes a resolved Ultralytics dataset YAML and returns its path.

    The configs in configs/data/ hold relative names only. This points `path`
    at the dataset root and rewrites any split list (configs/splits/*.txt,
    one image path per line relative to the root) to absolute image paths.

    Args:
        name: "random", "cross_session", "cluster_disjoint" or
            "external_test".

    Returns:
        Path to the resolved YAML under work/data_yaml/.
    """
    cfg = yaml.safe_load((DATA_CONFIGS / f"{name}.yaml").read_text())
    root = EXTERNAL_ROOT if name == "external_test" else DATA_ROOT
    out_dir = WORK / "data_yaml"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["path"] = str(root)
    for key in ("train", "val", "test"):
        value = cfg.get(key)
        if value and str(value).endswith(".txt"):
            lines = (SPLITS / value).read_text().split()
            listing = out_dir / value
            listing.write_text("".join(f"{root / l}\n" for l in lines))
            cfg[key] = str(listing)
    out = out_dir / f"{name}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def resolve_model(arg: str) -> str:
    """Returns the checkpoint for a run ID, or `arg` unchanged if it is a path."""
    return str(run_checkpoint(arg)) if arg in PAPER_RUNS else arg


def resolve_data(arg: str) -> str:
    """Returns the resolved YAML for a config name, or `arg` if it is a path."""
    if (DATA_CONFIGS / f"{arg}.yaml").is_file():
        return str(data_yaml(arg))
    return arg
