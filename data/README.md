# Data

## Release status

The public subset is `cow_keypoints_public.zip` on Zenodo
([DOI](https://doi.org/10.5281/zenodo.24689964)). It holds images and 20-keypoint annotations
for:

* **ISU dairy videos**: 2 videos, 1,746 training/validation frames recorded
  at the Iowa State University dairy.
* **Online videos (OVD, Test set 2)**: 25 clips, 2,244 frames from YouTube
  and stock footage. These are the frames the paper scored, so Test set 2
  results can be reproduced exactly.

```bash
python data/download_dataset.py     # downloads and unpacks
export COWPOSE_DATA=datasets/cow_keypoints_public/cow_pose
export COWPOSE_EXTERNAL=datasets/cow_keypoints_public/cow_pose_external_test
```

We cannot redistribute footage from the commercial farms. This covers most of
the training/validation frames and all of Test set 1 (IVD). For the same
reason, we do not release model weights trained on that footage, and the
paper's models cannot be retrained from the public subset alone. Results can
be checked against the per-run metrics in `../results/`, and the figures can
be regenerated from those metrics (see `../figures/README.md`).

The zip holds only the image and label folders. Its README
(`public_dataset_README.md`) is published next to it on Zenodo.
`build_public_dataset.py` is the script that built the zip from our cleaned
datasets; it copies only sources marked `planned` below.

`planned_sources.csv` lists all 100 source videos (58 training/validation,
17 IVD, 25 OVD), one row per video, with columns:

| Column | Meaning |
|---|---|
| `source_key` | Source video ID used throughout `configs/splits/` and `results/` |
| `set` | `train_val`, `test_ivd` or `test_ovd` |
| `origin` | `isu_dairy`, `commercial`, `youtube`, `vecteezy_stock` or `online` |
| `release` | `planned` (frames and annotations in the public zip) or `no` |
| `tasks` | Annotation task IDs (the `t<id>` in each frame filename) |
| `n_frames` | Annotated frames from this source |
| `url`, `start`, `end`, `mirror` | Online sources only: where to fetch the clip and whether to flip it horizontally |

URLs are filled in for the online clips as provenance; `download_ovd.py`
re-fetches the clips that also have a time range.

Rights to the Vecteezy videos (https://www.vecteezy.com/) were purchased.
YouTube videos were sourced from
https://github.com/fahimsohan/CattleLameness/blob/main/Data/video_sources.txt.

## Layout expected by the code

Point the environment variables at the dataset roots, or place them under
`datasets/` in the repository root (the defaults):

```
$COWPOSE_DATA                      (default datasets/cow_pose)
  train/  p8_t592_frame_000015.png  p8_t592_frame_000015.txt  ...
  val/    ...
$COWPOSE_EXTERNAL                  (default datasets/cow_pose_external_test)
  test/   p9_t778_frame_000000.png  p9_t778_frame_000000.txt  ...
```

Each image `p<project>_t<task>_frame_<n>.png` has a YOLO-pose label file with
one row per cow: `0 cx cy w h` followed by 20 `(x, y, v)` triplets, all
normalized to [0, 1]. `v` is 0 (not labeled), 1 (occluded) or 2 (visible).
The `train/` and `val/` folders hold the random split. The session-disjoint
and cluster-disjoint splits are lists of these same frames in
`configs/splits/`. `cowpose.paths.data_yaml()` turns those lists into absolute
paths when a run starts.

Keypoint order (index: name): 0 Nose, 1 Eye, 2 FarForeFoot,
3 FarForeFetlock, 4 FarForeKnee, 5 NearForeFoot, 6 NearForeFetlock,
7 NearForeKnee, 8 Withers, 9 Back, 10 TuberCoxae, 11 Tailhead,
12 FarHindHoof, 13 FarHindFetlock, 14 FarHindHock, 15 NearHindHoof,
16 NearHindFetlock, 17 NearHindHock, 18 Hipjoint, 19 Ischium. The same list
appears as a comment block in `configs/data/random.yaml`.

All footage shows the cow walking left to right. Clips filmed right to left
were mirrored before annotation (the `mirror` column). Near and far refer to
depth from the camera, so a mirrored clip keeps its keypoint names.

## Split files (`configs/splits/`)

| File | Contents |
|---|---|
| `frame_sources.csv` | Every frame with its session, source video, K=9 cluster, and its partition under each of the three protocols |
| `session_clusters_K9.csv` | DINOv3 K-means (K=9) cluster of each session (frozen assignment used in the paper) |
| `{train,val}_cross_session.txt` | Session-disjoint protocol |
| `{train,val}_cluster_disjoint_K9.txt` | Cluster-disjoint protocol |
| `external_test_selection.csv` | The 64 annotation tasks (42 source videos) in the external test set |
| `task_names.csv` | Task ID to source video |

## Rebuilding the online clips from source (optional)

```bash
pip install yt-dlp         # ffmpeg must also be on PATH
python data/download_ovd.py --dry-run
python data/download_ovd.py --out-dir data/ovd
```

Online videos can be re-encoded or taken down. The script flags any clip that
yields fewer frames than were annotated in it.
