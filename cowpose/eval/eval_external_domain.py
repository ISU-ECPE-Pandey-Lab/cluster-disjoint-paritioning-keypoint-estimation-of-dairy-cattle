"""Scores the 18 pose checkpoints on one source domain of the external test.

Source membership comes from derive_similarity_split_thresholds.py: the
Similarity Occlusion Index (SOI) of each external source video, thresholded at
tau (see results/external_test_similarity_split.yaml). "similar" is Test set
1 (IVD, 17 of 42 sources) and "dissimilar" is Test set 2 (OVD, 25 of 42).

For each checkpoint this runs one real model.val() over the union of the
domain's images, so the pooled number is a recomputed mAP50, not an average
of per-source APs. The per-source rows are copied verbatim from
results/external_test_three_regimes.csv: each of those is its own model.val()
call on a single-source subset, so it does not depend on the pool.

Output: results/external_test_three_regimes_<domain>.csv, the same schema as
external_test_three_regimes.csv.

Typical usage example:

    python -m cowpose.eval.eval_external_domain --domain similar
    python -m cowpose.eval.eval_external_domain --domain dissimilar
"""

import argparse
import csv
import os
import pathlib

from cowpose import paths
from cowpose.eval.eval_external_test import _checkpoint
from cowpose.eval.eval_external_test import COHORTS
from cowpose.eval.eval_external_test import DATA_YAML
from cowpose.eval.eval_external_test import group_by_source
from cowpose.eval.eval_external_test import load_sources
from cowpose.eval.eval_external_test import score_model
from cowpose.eval.eval_external_test import SELECTION
from cowpose.eval.eval_external_test import subset_yaml
from cowpose.eval.eval_external_test import WORK_DIR
from ultralytics import YOLO
import yaml

FULL_CSV = paths.RESULTS / "external_test_three_regimes.csv"
SPLIT_YAML = paths.RESULTS / "external_test_similarity_split.yaml"

_COLUMNS = ["run", "backbone", "regime", "seed", "val_map50", "scope",
            "source", "images", "pose_map50", "pose_map50_95", "box_map50"]


def _pooled_rows(union_yaml: pathlib.Path, n_images: int) -> list[dict]:
    """Runs one model.val() per checkpoint over the domain's image union."""
    rows = []
    specs = COHORTS["three_regimes"]
    for i, spec in enumerate(specs, start=1):
        print(f"[{i}/{len(specs)}] {spec['run']} "
              f"({spec['backbone']}, {spec['regime']}, seed {spec['seed']})")
        model = YOLO(str(_checkpoint(spec["run"], spec["project"])))
        scores = score_model(model, union_yaml)
        rows.append({
            "run": spec["run"], "backbone": spec["backbone"],
            "regime": spec["regime"], "seed": spec["seed"],
            "val_map50": spec["val_map50"], "scope": "pooled", "source": "ALL",
            "images": n_images, **scores,
        })
        print(f"    pose mAP50={scores['pose_map50']:.4f} "
              f"(val was {spec['val_map50']:.4f})")
    return rows


def _source_rows(keep_sources: set) -> list[dict]:
    """Copies the domain's per-source rows from the full external-test CSV."""
    with open(FULL_CSV, newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f)
                if row["scope"] == "source" and row["source"] in keep_sources]
    kept_sources = sorted({row["source"] for row in rows})
    print(f"copied {len(rows)} per-source rows over {len(kept_sources)} "
          "sources")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True,
                    choices=("similar", "dissimilar"))
    args = ap.parse_args()

    split_def = yaml.safe_load(SPLIT_YAML.read_text())
    keep_sources = set(split_def[args.domain])
    base = yaml.safe_load(DATA_YAML.read_text())
    split_dir = pathlib.Path(base["path"]) / base["test"]
    groups = group_by_source(split_dir, load_sources(SELECTION))
    kept_sources = sorted(s for s in groups if s in keep_sources)
    dropped = sorted(s for s in groups if s not in keep_sources)
    kept_images = sorted(img for s in kept_sources for img in groups[s])
    print(f"{len(kept_sources)} sources kept, {len(dropped)} dropped, "
          f"{len(kept_images)} images")
    union_yaml = subset_yaml(base, kept_images, WORK_DIR, args.domain)

    # Keep the Ultralytics runs/ tree out of the repo root.
    os.chdir(WORK_DIR)
    rows = _pooled_rows(union_yaml, len(kept_images))
    rows.extend(_source_rows(keep_sources))
    out_csv = paths.RESULTS / f"external_test_three_regimes_{args.domain}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in _COLUMNS})
    print(f"wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
