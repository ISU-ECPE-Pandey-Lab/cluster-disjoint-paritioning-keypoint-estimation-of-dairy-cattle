"""
Export one first-frame PNG per session for the cross-session split, so the
user can visually inspect train vs val sources.

Output layout:
  work/session_previews/
    train/
      <sessionId>__<sanitized_source_video>.png
    val/
      <sessionId>__<sanitized_source_video>.png
    manifest.csv   # split,session,source_video,frame_file
"""

import csv
from pathlib import Path
import re
import shutil
import sys

from cowpose import paths

DATA = paths.DATA_ROOT
TASK_NAMES_CSV = paths.SPLITS / "task_names.csv"
OUT_ROOT = paths.PREVIEWS


def load_task_names(csv_path: Path) -> dict[int, str]:
    """Reads the annotation-task id -> source-video name table."""
    with open(csv_path, newline="") as f:
        return {int(r["task_id"]): r["task_name"] for r in csv.DictReader(f)}


def sanitize(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return n[:120]


FRAME_PAT = re.compile(r"(p\d+_t\d+)_frame_(\d+)\.png")
TID_PAT = re.compile(r"p\d+_t(\d+)")


def first_frame_per_session(split_list: Path) -> dict[str, Path]:
    by_sess: dict[str, list[tuple[int, Path]]] = {}
    for line in split_list.read_text().splitlines():
        p = Path(line.strip())
        if not p.name:
            continue
        m = FRAME_PAT.match(p.name)
        if not m:
            continue
        sess = m.group(1)
        idx = int(m.group(2))
        candidate = DATA / p  # list paths are relative to the dataset root
        by_sess.setdefault(sess, []).append((idx, candidate))

    out = {}
    for sess, lst in by_sess.items():
        lst.sort(key=lambda x: x[0])
        for _, fp in lst:
            if fp.exists():
                out[sess] = fp
                break
        else:
            print(f"WARN: no frame on disk for {sess}", file=sys.stderr)
    return out


def export_split(split: str, split_list: Path, task_names: dict[int, str], manifest_rows: list):
    out_dir = OUT_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = first_frame_per_session(split_list)
    for sess in sorted(frames.keys()):
        src_frame = frames[sess]
        m = TID_PAT.match(sess)
        tid = int(m.group(1)) if m else -1
        tname = task_names.get(tid, f"unknown_t{tid}")
        safe = sanitize(tname)
        out_path = out_dir / f"{sess}__{safe}.png"
        shutil.copy2(src_frame, out_path)
        manifest_rows.append({
            "split": split,
            "session": sess,
            "source_video": tname,
            "frame_file": out_path.as_posix(),
        })
    print(f"{split}: wrote {len(frames)} previews -> {out_dir}")


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True)
    task_names = load_task_names(TASK_NAMES_CSV)
    print(f"loaded {len(task_names)} task names from {TASK_NAMES_CSV}")

    manifest_rows: list = []
    export_split("train", paths.SPLITS / "train_cross_session.txt", task_names, manifest_rows)
    export_split("val", paths.SPLITS / "val_cross_session.txt", task_names, manifest_rows)

    manifest_path = OUT_ROOT / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "session", "source_video", "frame_file"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"manifest: {manifest_path}  ({len(manifest_rows)} rows)")


if __name__ == "__main__":
    main()
