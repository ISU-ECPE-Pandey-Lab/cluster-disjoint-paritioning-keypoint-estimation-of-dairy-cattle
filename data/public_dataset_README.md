# Cow keypoints (public subset)

Images and 20-keypoint annotations released with the paper *Generalizable
and trackable keypoint estimation for dairy cattle: Handling information
leakage and dense occlusions in continuous videos*.

Code, the paper link and how to cite it:
https://github.com/ISU-ECPE-Pandey-Lab/Handling-information-leakage-and-dense-occlusion-in-cattle-pose-estimation

Dataset DOI: https://doi.org/10.5281/zenodo.24689964

## Contents

| Folder | Source | Videos | Frames |
|---|---|---|---|
| `cow_pose/train`, `cow_pose/val` | Iowa State University dairy | N_ISU_SOURCES | N_ISU_FRAMES |
| `cow_pose_external_test/test` | Online videos (OVD, Test set 2) | N_OVD_SOURCES | N_OVD_FRAMES |

This is the part of the paper's data we are able to share. Frames from the
commercial farms (most of the training/validation pool and all of Test set 1)
are not included. So you can:

* reproduce the paper's **Test set 2 (OVD)** results exactly, because these
  are the same frames and annotations the paper scored;
* use the ISU frames as extra training data or as examples of the format.

You cannot retrain the paper's models from this subset alone.

## Format

YOLO-pose, with each image next to its label file:

```
cow_pose/train/p9_t639_frame_000000.png
cow_pose/train/p9_t639_frame_000000.txt
```

Each label file has one row per cow: `0 cx cy w h` followed by 20
`(x, y, v)` triplets, all normalized to [0, 1]. `v` is 0 (not labeled),
1 (occluded) or 2 (visible). Keypoint order (index: name): 0 Nose, 1 Eye,
2 FarForeFoot, 3 FarForeFetlock, 4 FarForeKnee, 5 NearForeFoot,
6 NearForeFetlock, 7 NearForeKnee, 8 Withers, 9 Back, 10 TuberCoxae,
11 Tailhead, 12 FarHindHoof, 13 FarHindFetlock, 14 FarHindHock,
15 NearHindHoof, 16 NearHindFetlock, 17 NearHindHock, 18 Hipjoint,
19 Ischium. Near and far are depth from the camera.

All footage shows the cow walking left to right; clips filmed right to left
were mirrored before annotation (`mirror` in `sources.csv`).

`cow_pose/train` and `cow_pose/val` follow the paper's random split. Under
the session-disjoint and cluster-disjoint splits every ISU frame is in
training; `frames.csv` lists the partition of each frame under all three.

## Files

| File | Contents |
|---|---|
| `sources.csv` | One row per source video: set, origin, annotation task IDs, frame count, and the URL and time range for online clips |
| `frames.csv` | One row per frame: folder, source video, and partition under each split |
| `SHA256SUMS` | Checksum of every file, for `sha256sum -c SHA256SUMS` |

## Use with the code

```
export COWPOSE_DATA=/path/to/cow_keypoints_public/cow_pose
export COWPOSE_EXTERNAL=/path/to/cow_keypoints_public/cow_pose_external_test
```

## License

Annotations and ISU frames: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

Rights to the Vecteezy videos (https://www.vecteezy.com/) were purchased.
YouTube videos were sourced from
https://github.com/fahimsohan/CattleLameness/blob/main/Data/video_sources.txt.

## Citation

Please cite the paper (see the code repository above for the current
reference) and this dataset: https://doi.org/10.5281/zenodo.24689964
