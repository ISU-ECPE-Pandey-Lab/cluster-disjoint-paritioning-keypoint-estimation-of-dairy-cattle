# Cow keypoints (public subset)

Images and 20-keypoint annotations of walking dairy cows, released with the
paper *Evaluation of dairy cattle keypoint estimation under occlusion using
data partitions designed to reduce leakage*.
Code, documentation and citation:
https://github.com/ISU-ECPE-Pandey-Lab/Handling-information-leakage-and-dense-occlusion-in-cattle-pose-estimation

Part of the paper's data is proprietary and is not included.

## Contents of cow_keypoints_public.zip

| Folder | Frames |
|---|---|
| `cow_pose/train`, `cow_pose/val` | 1,746 frames from 2 Iowa State University dairy videos |
| `cow_pose_external_test/test` | 2,244 frames from 25 online videos (Test set 2) |

Each image has a YOLO-pose label file of the same name: one row per cow,
`0 cx cy w h` followed by 20 `(x, y, v)` keypoints, normalized to [0, 1].
`v` is 0 (not labeled), 1 (occluded) or 2 (visible).

## License

Annotations and ISU frames: CC BY 4.0. Online videos remain subject to their
original hosts' terms.
