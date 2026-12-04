"""Scores Paper 1 pose checkpoints on the held-out external test set.

Runs every checkpoint against the set built from the newly annotated CVAT
tasks, and breaks the result down by source video as well as pooled. The
per-source split matters because the set is uneven: two sources supply most of
the images, so a single pooled number mostly describes those two sessions.

The `three_regimes` cohort is the one behind the external-test figures:
three split protocols (random, session-disjoint, cluster-disjoint) by two
backbones by three seeds.

Typical usage example:

    python -m cowpose.eval.eval_external_test --cohort three_regimes
    python -m cowpose.eval.eval_external_test --runs w52_yolov8_seed1_clusterdisjoint
"""

import argparse
import collections
import csv
import pathlib
import re
import sys

from cowpose import paths
from ultralytics import YOLO
import yaml

DATA_YAML = paths.data_yaml("external_test")
SELECTION = paths.SPLITS / "external_test_selection.csv"
WORK_DIR = paths.WORK / "external_test_work"
TASK_RE = re.compile(r"^(p\d+_t(\d+))_")

# The three split protocols, three seeds each, per backbone: (run ID, unused
# project field, backbone, regime, seed, validation mAP50(P) reported in the
# manuscript). Run IDs map to checkpoints through paths.PAPER_RUNS.
THREE_REGIMES = [
    ("w28_yolov8_seed1_randomsplit", "lameness_yolov8", "YOLOv8m",
     "random", 1, 0.9715),
    ("w30_yolov8_seed2_randomsplit", "lameness_yolov8", "YOLOv8m",
     "random", 2, 0.9792),
    ("w36_yolov8_seed3_randomsplit", "lameness_yolov8", "YOLOv8m",
     "random", 3, 0.9588),
    ("w44_yolov8_seed1_crosssession_clean2", "lameness_yolov8", "YOLOv8m",
     "session", 1, 0.9507),
    ("w45_yolov8_seed2_crosssession_clean", "lameness_yolov8", "YOLOv8m",
     "session", 2, 0.9367),
    ("w46_yolov8_seed3_crosssession_clean", "lameness_yolov8", "YOLOv8m",
     "session", 3, 0.9330),
    ("w52_yolov8_seed1_clusterdisjoint", "lameness_yolov8", "YOLOv8m",
     "cluster", 1, 0.8798),
    ("w54_yolov8_seed2_clusterdisjoint", "lameness_yolov8", "YOLOv8m",
     "cluster", 2, 0.8613),
    ("w56_yolov8_seed3_clusterdisjoint", "lameness_yolov8", "YOLOv8m",
     "cluster", 3, 0.8590),
    ("w27_yolo26_seed1_randomsplit", "lameness_yolo26", "YOLO26m",
     "random", 1, 0.9899),
    ("w29c_yolo26_seed2_randomsplit", "lameness_yolo26", "YOLO26m",
     "random", 2, 0.9906),
    ("w31_yolo26_seed3_randomsplit", "lameness_yolo26", "YOLO26m",
     "random", 3, 0.9909),
    ("w41_yolo26_seed1_crosssession_clean2", "lameness_yolo26", "YOLO26m",
     "session", 1, 0.9310),
    ("w42_yolo26_seed2_crosssession_clean", "lameness_yolo26", "YOLO26m",
     "session", 2, 0.9359),
    ("w43_yolo26_seed3_crosssession_clean", "lameness_yolo26", "YOLO26m",
     "session", 3, 0.9317),
    ("w51_yolo26_seed1_clusterdisjoint", "lameness_yolo26", "YOLO26m",
     "cluster", 1, 0.8713),
    ("w53_yolo26_seed2_clusterdisjoint", "lameness_yolo26", "YOLO26m",
     "cluster", 2, 0.8597),
    ("w55_yolo26_seed3_clusterdisjoint", "lameness_yolo26", "YOLO26m",
     "cluster", 3, 0.8529),
]

_FIELDS = ("run", "project", "backbone", "regime", "seed", "val_map50")
COHORTS = {
    "three_regimes": [dict(zip(_FIELDS, r)) for r in THREE_REGIMES],
}
DEFAULT_OUT = {
    "three_regimes": paths.RESULTS / "external_test_three_regimes.csv",
}


def load_sources(path: pathlib.Path) -> dict[str, str]:
    """Maps each kept task ID to its underlying source video.

    Args:
        path: configs/external_test_selection.csv (task ID -> source video).

    Returns:
        A mapping of task ID string to source key.

    Raises:
        FileNotFoundError: If the selection CSV is missing.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; it ships in configs/"
        )
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["task_id"]: row["source"]
            for row in csv.DictReader(f)
            if row["decision"] == "keep"
        }


def group_by_source(
    split_dir: pathlib.Path, sources: dict[str, str]
) -> dict[str, list[pathlib.Path]]:
    """Buckets the test images by the source video they came from.

    Args:
        split_dir: Directory holding the flat test split.
        sources: Task ID to source mapping.

    Returns:
        A mapping of source key to its image paths, sorted for stability.
    """
    groups = collections.defaultdict(list)
    for image in sorted(split_dir.iterdir()):
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        match = TASK_RE.match(image.name)
        if not match:
            continue
        source = sources.get(match.group(2))
        if source:
            groups[source].append(image)
    return dict(groups)


def subset_yaml(
    base: dict, images: list[pathlib.Path], work_dir: pathlib.Path, tag: str
) -> pathlib.Path:
    """Writes a dataset YAML restricted to one source's images.

    Ultralytics accepts a text file of image paths in place of a directory,
    and resolves each label beside its image when the path holds no `images`
    segment, which is how the flat split is laid out.

    Args:
        base: The full dataset YAML, reused for nc, names, and kpt_shape.
        images: Images to include.
        work_dir: Directory for the generated list and YAML.
        tag: Short name for this subset, used in the filenames.

    Returns:
        Path to the generated YAML.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    listing = work_dir / f"{tag}.txt"
    listing.write_text("\n".join(str(p) for p in images) + "\n")

    spec = dict(base)
    spec.pop("path", None)
    # The base YAML points train and val at the test split so ultralytics will
    # load it at all; point every split at this subset's list file, otherwise
    # they stay relative and resolve against the wrong directory.
    for split in ("train", "val", "test"):
        spec[split] = str(listing)
    out = work_dir / f"{tag}.yaml"
    out.write_text(yaml.safe_dump(spec, sort_keys=False))
    return out


def score_model(model: YOLO, data: pathlib.Path) -> dict[str, float]:
    """Validates one model against one dataset YAML."""
    metrics = model.val(
        data=str(data), split="test", verbose=False, plots=False
    )
    return {
        "pose_map50": float(metrics.pose.map50),
        "pose_map50_95": float(metrics.pose.map),
        "box_map50": float(metrics.box.map50),
    }


def _checkpoint(run: str, project: str) -> pathlib.Path:
    """Returns the best weights for a run, or raises if they are missing."""
    del project  # Checkpoints are located by run ID alone.
    path = paths.run_checkpoint(run)
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    return path


def evaluate(
    runs: list[dict], data_yaml: pathlib.Path, per_source: bool
) -> list[dict]:
    """Scores every run pooled, and optionally per source video.

    Args:
        runs: Run records carrying run, project, backbone, regime, and seed.
        data_yaml: The external test dataset YAML.
        per_source: Whether to also score each source separately.

    Returns:
        One row per run and scope.
    """
    base = yaml.safe_load(data_yaml.read_text())
    split_dir = pathlib.Path(base["path"]) / base["test"]
    groups = group_by_source(split_dir, load_sources(SELECTION))
    print(f"Test split: {split_dir} ({len(groups)} sources)")

    subsets = {}
    if per_source:
        for source, images in sorted(groups.items()):
            tag = source.replace("::", "_").replace(" ", "_")
            subsets[source] = (subset_yaml(base, images, WORK_DIR, tag),
                               len(images))

    rows = []
    for i, spec in enumerate(runs, start=1):
        run = spec["run"]
        tag = f"{spec['backbone']}, {spec['regime']}, seed {spec['seed']}"
        print(f"\n=== [{i}/{len(runs)}] {run} ({tag}) ===")
        model = YOLO(str(_checkpoint(run, spec["project"])))
        meta = {k: spec[k] for k in ("run", "backbone", "regime", "seed",
                                     "val_map50")}

        pooled = score_model(model, data_yaml)
        n_pooled = sum(len(v) for v in groups.values())
        rows.append({**meta, "scope": "pooled", "source": "ALL",
                     "images": n_pooled, **pooled})
        print(f"  pooled  n={n_pooled:<5} "
              f"pose mAP50={pooled['pose_map50']:.4f}  "
              f"(val was {spec['val_map50']:.4f})")

        for source, (source_yaml, count) in subsets.items():
            scores = score_model(model, source_yaml)
            rows.append({**meta, "scope": "source", "source": source,
                         "images": count, **scores})
            print(f"  {source:<22} n={count:<5} "
                  f"pose mAP50={scores['pose_map50']:.4f}")
    return rows


def _write(rows: list[dict], path: pathlib.Path) -> None:
    """Writes the results table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict]) -> None:
    """Prints the pooled mean and spread for each regime and backbone."""
    pooled = collections.defaultdict(list)
    for row in rows:
        if row["scope"] == "pooled":
            pooled[(row["regime"], row["backbone"])].append(row["pose_map50"])

    print("\nPooled external-test pose mAP50:")
    for key, values in sorted(pooled.items()):
        mean = sum(values) / len(values)
        spread = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        print(f"  {key[0]:<15} {key[1]:<9} {mean:.4f} +/- {spread:.4f}  "
              f"(n={len(values)} seeds)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score pose checkpoints on the external test set"
    )
    parser.add_argument(
        "--cohort", choices=sorted(COHORTS), default="three_regimes",
        help="Which set of runs to score (default: three_regimes)",
    )
    parser.add_argument(
        "--data", type=pathlib.Path, default=DATA_YAML,
        help=f"Dataset YAML (default: {DATA_YAML})",
    )
    parser.add_argument(
        "--runs", nargs="*", default=None,
        help="Run names to score (default: every run in the cohort)",
    )
    parser.add_argument(
        "--no-per-source", action="store_true",
        help="Score only the pooled set, skipping the per-source breakdown",
    )
    parser.add_argument(
        "--out", type=pathlib.Path, default=None,
        help="Results CSV (default: depends on --cohort)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    runs = COHORTS[args.cohort]
    if args.runs:
        known = {spec["run"] for spec in runs}
        unknown = [r for r in args.runs if r not in known]
        if unknown:
            print(f"Unknown run(s) for cohort {args.cohort}: {unknown}",
                  file=sys.stderr)
            sys.exit(1)
        runs = [spec for spec in runs if spec["run"] in set(args.runs)]

    out = args.out or DEFAULT_OUT[args.cohort]
    rows = evaluate(runs, args.data, per_source=not args.no_per_source)
    _write(rows, out)
    _summarize(rows)
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
