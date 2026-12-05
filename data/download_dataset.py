"""Downloads and unpacks the public cow keypoint dataset from Zenodo.

Fetches cow_keypoints_public.zip and extracts it so that
the default dataset locations in cowpose/paths.py resolve:

    datasets/cow_keypoints_public/cow_pose
    datasets/cow_keypoints_public/cow_pose_external_test

Typical usage example:

    python data/download_dataset.py
    export COWPOSE_DATA=datasets/cow_keypoints_public/cow_pose
    export COWPOSE_EXTERNAL=datasets/cow_keypoints_public/cow_pose_external_test
"""

import argparse
import pathlib
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = ("https://zenodo.org/records/24689964/files/"
       "cow_keypoints_public.zip")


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
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(args.out_dir)
    print(f"Extracted to {args.out_dir / 'cow_keypoints_public'}")


if __name__ == "__main__":
    main()
