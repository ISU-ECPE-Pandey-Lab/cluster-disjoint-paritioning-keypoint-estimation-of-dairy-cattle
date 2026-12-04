"""
clean_pose_dataset.py

Audits and optionally cleans the YOLO pose dataset for known annotation defects.

Known defect: some bboxes extend to the top of the frame (annotation error), making them
taller than wide. YOLO box loss trains against these bad targets, causing predicted boxes
to stretch to the top of the image at inference time.

Usage:
  # Dry run -- report only, no writes:
  python -m cowpose.data.clean_pose_dataset

  # Write cleaned copy:
  python -m cowpose.data.clean_pose_dataset --write

  # Custom thresholds:
  python -m cowpose.data.clean_pose_dataset --write --top-thresh 0.020
"""

import argparse
from collections import defaultdict
import json
import pathlib
import re
import sys

from cowpose import paths

SRC_DEFAULT = str(paths.RAW_ROOT)
DST_DEFAULT = str(paths.DATA_ROOT)
# NOTE: in this dataset h > w is NORMAL (landscape images, so normalized h > normalized w).
# The defect is extreme outliers: h/w >> median. Threshold of 5.0 filters clear errors
# while keeping the typical h/w of 1.0-2.5 that appears in side-view cow frames.
REPORT_DEFAULT = str(paths.RESULTS / "dataset_clean_report.json")
MAX_HW_RATIO = 5.0
NUM_KP = 20
MIN_VISIBLE_KP = 5


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT)
    ap.add_argument("--dst", default=DST_DEFAULT)
    ap.add_argument("--write", action="store_true", help="Write cleaned files to --dst")
    ap.add_argument("--max-hw-ratio", type=float, default=MAX_HW_RATIO,
                    help="Drop bboxes with h/w > this (default 5.0)")
    ap.add_argument("--splits", default="train,val",
                    help="Comma-separated splits to process (default: train,val)")
    ap.add_argument("--report", type=pathlib.Path,
                    default=pathlib.Path(REPORT_DEFAULT),
                    help=f"Report JSON path (default: {REPORT_DEFAULT})")
    args = ap.parse_args()

    # The --dst default is the Paper 1 training set. Writing a different
    # source into it would silently corrupt that dataset, so refuse instead.
    if args.write and args.dst == DST_DEFAULT and args.src != SRC_DEFAULT:
        ap.error(
            f"refusing to write {args.src} into the default --dst "
            f"{DST_DEFAULT}; pass an explicit --dst"
        )
    return args


def check_line(line: str, max_hw_ratio: float):
    """
    Returns (keep: bool, modified_line: str | None, issues: list[str])
    """
    parts = line.strip().split()
    if len(parts) != 65:
        return False, None, ["malformed"]

    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

    if w < 0.005 or h < 0.005:
        return False, None, ["zero_area"]

    if w >= 0.99 or h >= 0.99:
        return False, None, ["whole_image_bbox"]

    # Extreme h/w outliers: h/w > 5 is clearly wrong for a side-view cow.
    # (h > w is NORMAL for this dataset in normalized coords; 5.0 filters clear errors.)
    if w > 0 and (h / w) > max_hw_ratio:
        return False, None, ["extreme_hw"]

    kp_parts = parts[5:]
    visible_count = 0
    for i in range(NUM_KP):
        kx = float(kp_parts[i * 3])
        ky = float(kp_parts[i * 3 + 1])
        v = int(kp_parts[i * 3 + 2])
        if kx == 0.0 and ky == 0.0 and v > 0:
            return False, None, ["kp_zero"]
        elif v > 0 and (kx < 0.0 or kx > 1.0 or ky < 0.0 or ky > 1.0):
            return False, None, ["kp_oob"]
        if v > 0:
            visible_count += 1

    if visible_count < MIN_VISIBLE_KP:
        return False, None, ["unannotated"]

    return True, None, []


def process_split(src_split: pathlib.Path, dst_split, max_hw_ratio: float, write: bool):
    counts = defaultdict(int)
    per_session = defaultdict(lambda: defaultdict(int))

    txt_files = sorted(src_split.glob("*.txt"))
    counts["total_files"] = len(txt_files)

    for txt_path in txt_files:
        m = re.match(r"(p\d+_t\d+)", txt_path.stem)
        session_key = m.group(1) if m else "unknown"

        lines = txt_path.read_text().splitlines()
        kept_lines = []

        for line in lines:
            if not line.strip():
                continue
            counts["total_annotations"] += 1
            per_session[session_key]["total"] += 1

            keep, modified_line, issues = check_line(line, max_hw_ratio)

            for issue in issues:
                counts[issue] += 1
                per_session[session_key][issue] += 1

            if keep:
                kept_lines.append(line)
            else:
                counts["filtered_annotations"] += 1
                per_session[session_key]["filtered"] += 1

        if write and dst_split is not None:
            dst_file = dst_split / txt_path.name
            if kept_lines:
                dst_file.write_text("\n".join(kept_lines) + "\n")
                for ext in (".png", ".jpg", ".jpeg"):
                    src_img = src_split / (txt_path.stem + ext)
                    if src_img.exists():
                        dst_img = dst_split / src_img.name
                        if not dst_img.exists():
                            dst_img.symlink_to(src_img.resolve())
                        break
            elif dst_file.exists():
                dst_file.unlink()

    return counts, dict(per_session)


def main():
    args = parse_args()
    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst) if args.write else None

    if not src.exists():
        print(f"ERROR: source not found: {src}", file=sys.stderr)
        sys.exit(1)

    if args.write and dst:
        print(f"Writing cleaned dataset to: {dst}")

    report = {"splits": {}}
    total_annotations = 0
    total_filtered = 0

    split_names = [x.strip() for x in args.splits.split(",") if x.strip()]
    for split_name in split_names:
        src_split = src / split_name
        if not src_split.exists():
            continue

        dst_split = None
        if args.write and dst:
            dst_split = dst / split_name
            dst_split.mkdir(parents=True, exist_ok=True)

        print(f"Processing {split_name}/ ...")
        counts, per_session = process_split(src_split, dst_split, args.max_hw_ratio, args.write)
        report["splits"][split_name] = {"counts": dict(counts), "per_session": per_session}
        total_annotations += counts.get("total_annotations", 0)
        total_filtered += counts.get("filtered_annotations", 0)

        print(f"  {counts.get('total_annotations',0)} annotations, "
              f"{counts.get('filtered_annotations',0)} filtered "
              f"({counts.get('extreme_hw',0)} extreme_hw, "
              f"{counts.get('whole_image_bbox',0)} whole_image_bbox, "
              f"{counts.get('zero_area',0)} zero_area, "
              f"{counts.get('malformed',0)} malformed, "
              f"{counts.get('unannotated',0)} unannotated, "
              f"{counts.get('kp_zero',0)} kp_zero, "
              f"{counts.get('kp_oob',0)} kp_oob)")

    report["summary"] = {
        "total_annotations": total_annotations,
        "filtered_annotations": total_filtered,
        "pct_filtered": round(100 * total_filtered / max(total_annotations, 1), 2),
    }

    report_path = args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nReport: {report_path}")
    print(f"Summary: {total_annotations} total, {total_filtered} filtered "
          f"({report['summary']['pct_filtered']}%)")

    if not args.write:
        print("\nDry run only. Re-run with --write to create cleaned dataset.")


if __name__ == "__main__":
    main()
