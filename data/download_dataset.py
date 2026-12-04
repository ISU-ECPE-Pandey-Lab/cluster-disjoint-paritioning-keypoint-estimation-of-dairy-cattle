"""Downloads and unpacks the public cow keypoint dataset from Zenodo.

Fetches cow_keypoints_public.zip, checks its SHA-256, and extracts it so that
the default dataset locations in cowpose/paths.py resolve:

    datasets/cow_keypoints_public/cow_pose
    datasets/cow_keypoints_public/cow_pose_external_test

Typical usage example:

    python data/download_dataset.py
    export COWPOSE_DATA=datasets/cow_keypoints_public/cow_pose
    export COWPOSE_EXTERNAL=datasets/cow_keypoints_public/cow_pose_external_test
"""

import argparse
import hashlib
import pathlib
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = ("https://zenodo.org/records/24689964/files/"
       "cow_keypoints_public.zip")
SHA256 = "a3566005f598d36cf89c0976f529be3cb24f5b5752cf1758d0fcfd55acb81692"


def sha256(path: pathlib.Path) -> str:
    """Returns the hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=pathlib.Path,
                        default=ROOT / "datasets")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    archive = args.out_dir / "cow_keypoints_public.zip"
    if not archive.is_file():
        print(f"Downloading {URL} (~10 GB)")
        urllib.request.urlretrieve(URL, archive)
    if sha256(archive) != SHA256:
        sys.exit(f"Checksum mismatch for {archive}; delete it and retry.")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(args.out_dir)
    print(f"Extracted to {args.out_dir / 'cow_keypoints_public'}")


if __name__ == "__main__":
    main()
