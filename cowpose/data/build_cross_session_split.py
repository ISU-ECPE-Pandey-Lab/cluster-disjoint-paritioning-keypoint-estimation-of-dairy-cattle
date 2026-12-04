"""
build_cross_session_split.py

Builds a cross-session train/val split for the cow pose dataset.
No recording session appears in both train and val sets.

Reads images from the cleaned dataset and writes train_cross_session.txt and
val_cross_session.txt (paths relative to the dataset root) to configs/splits/,
where training reads them. With the defaults this reproduces the paper's files.

Usage:
  python -m cowpose.data.build_cross_session_split
  python -m cowpose.data.build_cross_session_split --val-ratio 0.2 --seed 1
"""

import argparse
import pathlib
import random
import re
import sys

from cowpose import paths

SRC_DEFAULT = str(paths.DATA_ROOT)
OUT_DEFAULT = str(paths.SPLITS)
VAL_RATIO = 0.20
SEED = 1


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC_DEFAULT,
                    help="Cleaned dataset directory (output of clean_pose_dataset.py --write)")
    ap.add_argument("--out", default=OUT_DEFAULT,
                    help="Output directory for .txt index files")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--seed", type=int, default=SEED)
    return ap.parse_args()


def extract_session(filename: str) -> str:
    m = re.match(r"(p\d+_t\d+)", filename)
    return m.group(1) if m else "unknown"


def main():
    args = parse_args()
    src = pathlib.Path(args.src)
    out = pathlib.Path(args.out)

    if not src.exists():
        print(f"ERROR: source not found: {src}", file=sys.stderr)
        print("Run: python -m cowpose.data.clean_pose_dataset --write", file=sys.stderr)
        sys.exit(1)

    # Collect all images and group by session
    session_to_images: dict[str, list[str]] = {}
    for split_dir in ("train", "val"):
        split_path = src / split_dir
        if not split_path.exists():
            continue
        for img in sorted(split_path.glob("*.png")):
            session = extract_session(img.name)
            session_to_images.setdefault(session, []).append(
                img.relative_to(src).as_posix())

    sessions = sorted(session_to_images.keys())
    total_images = sum(len(v) for v in session_to_images.values())
    print(f"Found {len(sessions)} sessions, {total_images} images")

    # Shuffle and split sessions
    rng = random.Random(args.seed)
    rng.shuffle(sessions)
    n_val = max(1, round(len(sessions) * args.val_ratio))
    val_sessions = set(sessions[-n_val:])
    train_sessions = set(sessions[:-n_val])

    overlap = train_sessions & val_sessions
    assert len(overlap) == 0, f"Session overlap: {overlap}"

    train_images = sorted(img for s in train_sessions for img in session_to_images[s])
    val_images = sorted(img for s in val_sessions for img in session_to_images[s])

    out.mkdir(parents=True, exist_ok=True)
    train_txt = out / "train_cross_session.txt"
    val_txt = out / "val_cross_session.txt"
    train_txt.write_text("\n".join(train_images) + "\n")
    val_txt.write_text("\n".join(val_images) + "\n")

    total = len(train_images) + len(val_images)
    print(f"Train: {len(train_sessions)} sessions, {len(train_images)} images ({100*len(train_images)/total:.1f}%)")
    print(f"Val:   {len(val_sessions)} sessions, {len(val_images)} images ({100*len(val_images)/total:.1f}%)")
    print(f"Written: {train_txt}")
    print(f"Written: {val_txt}")
    print("Session overlap check: PASSED")


if __name__ == "__main__":
    main()
