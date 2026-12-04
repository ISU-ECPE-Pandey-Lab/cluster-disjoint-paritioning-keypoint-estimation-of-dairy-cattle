"""Builds cow_keypoints_public/ and its zip from the cleaned datasets.

Only sources whose `release` is `planned` in planned_sources.csv are copied;
every other source is refused. Images and labels are copied byte for byte
from the datasets the paper used, so the released Test set 2 is exactly the
one the paper scored.

Output:
  <out-dir>/cow_keypoints_public/
    cow_pose/{train,val}/          released train/val frames (random split)
    cow_pose_external_test/test/   released external-test frames
    README.md  sources.csv  frames.csv  SHA256SUMS
  <out-dir>/cow_keypoints_public.zip (+ .sha256)

Typical usage example:

    python data/build_public_dataset.py --out-dir /data/release
"""

import argparse
import csv
import hashlib
import pathlib
import shutil
import socket
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from cowpose import paths  # pylint: disable=wrong-import-position

HERE = pathlib.Path(__file__).resolve().parent
SOURCES_CSV = HERE / "planned_sources.csv"
README_TEMPLATE = HERE / "public_dataset_README.md"
FRAME_SOURCES = paths.SPLITS / "frame_sources.csv"
NAME = "cow_keypoints_public"


def sha256(path: pathlib.Path) -> str:
    """Returns the hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def task_of(basename: str) -> str:
    """Returns the task ID in a frame name such as p9_t639_frame_000000.png."""
    return basename.split("_")[1][1:]


def released_sources() -> tuple[list[dict], dict[str, dict]]:
    """Returns the released rows and a task ID -> row map over all rows."""
    rows = list(csv.DictReader(SOURCES_CSV.open()))
    unknown = {r["release"] for r in rows} - {"planned", "no"}
    if unknown:
        sys.exit(f"Unreviewed release values in {SOURCES_CSV}: {unknown}")
    by_task = {t: r for r in rows for t in r["tasks"].split()}
    return [r for r in rows if r["release"] == "planned"], by_task


def collect_frames(by_task: dict[str, dict], data_root: pathlib.Path,
                   external_root: pathlib.Path) -> list[dict]:
    """Lists every released image with its source folder and split labels."""
    partitions = {r["basename"]: r
                  for r in csv.DictReader(FRAME_SOURCES.open())}
    frames = []
    for root, folders, out in ((data_root, ("train", "val"), "cow_pose"),
                               (external_root, ("test",),
                                "cow_pose_external_test")):
        for folder in folders:
            for image in sorted((root / folder).glob("*.png")):
                row = by_task.get(task_of(image.name))
                if row is None:
                    sys.exit(f"{image.name}: task not in {SOURCES_CSV.name}")
                if row["release"] != "planned":
                    continue
                part = partitions.get(image.name, {})
                frames.append({
                    "image": image,
                    "dest": f"{out}/{folder}/{image.name}",
                    "source_key": row["source_key"],
                    "set": row["set"],
                    "split_random": part.get("split_random", ""),
                    "split_session": part.get("split_session", ""),
                    "split_cluster": part.get("split_cluster", ""),
                })
    return frames


def check_counts(frames: list[dict], released: list[dict]) -> None:
    """Exits unless each released source has exactly n_frames images."""
    counts = {}
    for f in frames:
        counts[f["source_key"]] = counts.get(f["source_key"], 0) + 1
    bad = [(r["source_key"], r["n_frames"], counts.get(r["source_key"], 0))
           for r in released if int(r["n_frames"]) != counts.get(
               r["source_key"], 0)]
    if bad:
        sys.exit("Frame count mismatch (source, expected, found):\n"
                 + "\n".join(map(str, bad)))


def fill_readme(released: list[dict], frames: list[dict]) -> str:
    """Returns the dataset README with the counts filled in."""
    def count(rows, key, value):
        return str(sum(1 for r in rows if r[key] == value))
    return (README_TEMPLATE.read_text()
            .replace("N_ISU_SOURCES", count(released, "origin", "isu_dairy"))
            .replace("N_ISU_FRAMES", count(frames, "set", "train_val"))
            .replace("N_OVD_SOURCES", count(released, "set", "test_ovd"))
            .replace("N_OVD_FRAMES", count(frames, "set", "test_ovd")))


def build(out_dir: pathlib.Path, data_root: pathlib.Path,
          external_root: pathlib.Path) -> pathlib.Path:
    """Copies, verifies and zips the release; returns the zip path."""
    released, by_task = released_sources()
    frames = collect_frames(by_task, data_root, external_root)
    check_counts(frames, released)

    root = out_dir / NAME
    if root.exists():
        sys.exit(f"{root} exists; remove it first.")
    sums = {}
    for f in frames:
        label = f["image"].with_suffix(".txt")
        if not label.is_file():
            sys.exit(f"Missing label: {label}")
        for src in (f["image"], label):
            rel = str(pathlib.PurePosixPath(f["dest"]).with_suffix(src.suffix))
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            sums[rel] = sha256(dest)
            if sums[rel] != sha256(src):
                sys.exit(f"Copy differs from source: {src}")

    (root / "README.md").write_text(fill_readme(released, frames))
    with (root / "sources.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(released[0]))
        writer.writeheader()
        writer.writerows(released)
    with (root / "frames.csv").open("w", newline="") as fh:
        fields = ["dest", "source_key", "set", "split_random",
                  "split_session", "split_cluster"]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(frames)
    for meta in ("README.md", "sources.csv", "frames.csv"):
        sums[meta] = sha256(root / meta)
    (root / "SHA256SUMS").write_text(
        "".join(f"{h}  {p}\n" for p, h in sorted(sums.items())))

    archive = out_dir / f"{NAME}.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                kind = (zipfile.ZIP_STORED if path.suffix == ".png"
                        else zipfile.ZIP_DEFLATED)
                zf.write(path, f"{NAME}/{path.relative_to(root)}",
                         compress_type=kind)
    digest = sha256(archive)
    archive.with_name(archive.name + ".sha256").write_text(
        f"{digest}  {archive.name}\n")
    print(f"{len(frames)} images from {len(released)} sources")
    print(f"{socket.gethostname()}:{archive}  sha256 {digest}")
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--data", type=pathlib.Path, default=paths.DATA_ROOT,
                        help="cleaned train/val dataset root")
    parser.add_argument("--external", type=pathlib.Path,
                        default=paths.EXTERNAL_ROOT,
                        help="cleaned external-test dataset root")
    args = parser.parse_args()
    build(args.out_dir, args.data, args.external)


if __name__ == "__main__":
    main()
