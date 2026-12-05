# Evaluation of dairy cattle keypoint estimation under occlusion

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24689964.svg)](https://doi.org/10.5281/zenodo.24689964)

Code for the paper:

> **Evaluation of dairy cattle keypoint estimation under occlusion using data
> partitions designed to reduce leakage.**
> Mason Inman, Penny Sukitjakamin, Maegan Jia Yin Beh, Bhoomika Naik,
> Santosh Pandey. Manuscript under review, 2026.

Electrical and Computer Engineering Department and Agricultural and
Biosystems Engineering Department, Iowa State University, Ames, IA, USA.
Corresponding authors: Mason Inman (mjinman@iastate.edu) and Santosh Pandey
(pandey@iastate.edu).

## Citation

If you use this code or the dataset, please cite the paper:

```bibtex
@misc{inman2026cowpose,
  title  = {Evaluation of dairy cattle keypoint estimation under occlusion
            using data partitions designed to reduce leakage},
  author = {Inman, Mason and Sukitjakamin, Penny and Beh, Maegan Jia Yin and
            Naik, Bhoomika and Pandey, Santosh},
  year   = {2026},
  note   = {Manuscript under review}
}
```

and the dataset:

```bibtex
@misc{inman2026cowposedata,
  title     = {Cow keypoints (public subset)},
  author    = {Inman, Mason and Sukitjakamin, Penny and Beh, Maegan Jia Yin and
               Naik, Bhoomika and Pandey, Santosh},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24689964}
}
```

## Data availability

Part of the dataset is proprietary: footage recorded on commercial farms is
owned by those farms and cannot be shared. The authors have made the data
they have the rights to publish available at
https://doi.org/10.5281/zenodo.24689964.

## Overview

We train 20-keypoint pose models (YOLOv8m-pose and YOLO26m-pose) on side-view
videos of walking dairy cows and compare three ways to split the frames into
training and validation sets:

* **Random**: frames are assigned at random, so near-identical neighboring
  frames from one video can end up on both sides.
* **Session-disjoint**: all frames from one recording session go to the same
  side.
* **Cluster-disjoint**: sessions are grouped by scene appearance (DINOv3
  ViT-B/16 embeddings, PCA to 32 dimensions, K-means with K=9). Whole clusters
  are held out for validation, chosen to maximize the visual gap between
  training and validation.

Models are then scored on an external test set of 42 unseen source videos.
The Similarity Occlusion Index (SOI) divides these videos into in-domain videos
(IVD, Test set 1) and out-of-domain online videos (OVD, Test set 2).

## Repository layout

```
train.py                  train one model (backbone x protocol x seed)
cowpose/
  paths.py                every path in one place; override with env vars
  data/                   dataset cleaning, split construction, DINOv3 clustering
  eval/                   PCKh, OKS, AP and SOI evaluation
  figures/                one module per manuscript figure
configs/
  data/                   Ultralytics dataset YAMLs, one per protocol + external test
  splits/                 frozen frame lists and cluster assignments from the paper
results/                  every metric behind the paper's figures and tables
figures/                  make_figures.sh and the figure-to-module map
data/                     dataset download, source list, release build script
scripts/                  pipeline.sh: run any step of the pipeline
```

## Installation

Tested with Python 3.11, CUDA 12 and one NVIDIA GPU (24 GB).

```bash
git clone https://github.com/ISU-ECPE-Pandey-Lab/Handling-information-leakage-and-dense-occlusion-in-cattle-pose-estimation.git cowpose && cd cowpose
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

The DINOv3 model used for scene clustering and the SOI (steps 3 and 7) is
gated on Hugging Face. Request access at
https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m, then run
`hf auth login` once. The other steps do not need it.

Run every command from the repository root. Modules are run as
`python -m cowpose.<package>.<module>`.

## Pipeline

The method follows Fig. 2 of the paper. Each step is one command, run from
the repository root:

```bash
bash scripts/pipeline.sh <step>     # step number or name
```

| Step | Name | What it does | Paper | Needs |
|---|---|---|---|---|
| 1 | `data` | Download the public dataset from Zenodo | | |
| 2 | `clean` | Turn the raw CVAT export into the cleaned frame dataset | | raw export (not public) |
| 3 | `split` | Build the session-disjoint and cluster-disjoint splits | Figs. 7, 8 | images, GPU |
| 4 | `train` | Train 18 models: 2 backbones x 3 protocols x 3 seeds | | images, GPU |
| 5 | `validate` | AP, PCKh and per-keypoint OKS on each validation set | Figs. 9-12 | checkpoints |
| 6 | `test` | AP and PCKh on the external test set, per source video | Fig. 9 | checkpoints |
| 7 | `soi` | Similarity Occlusion Index; scores on IVD and OVD | Figs. 9, 13, 14 | checkpoints, images |
| 8 | `figures` | Redraw the figures from `results/` | Figs. 6-14 | none (`--with-data`: images) |

The outputs of steps 2-3 are frozen in `configs/splits/` and those of steps
5-7 in `results/`, so every step can run on its own. With only the public
subset you can run steps 1 and 8; the other steps need the commercial-farm
frames or the trained weights, which are not released (see
[data/README.md](data/README.md)).

### 1. Data

```bash
bash scripts/pipeline.sh data       # python data/download_dataset.py
```

The public subset (ISU dairy frames and the online test videos, Test set 2,
with all their annotations) is on Zenodo
([DOI](https://doi.org/10.5281/zenodo.24689964)). Point the code at your copy
with environment variables. The defaults are folders under `datasets/`,
`runs/` and `work/` in the repository root:

| Variable | Contents | Default |
|---|---|---|
| `COWPOSE_DATA` | Training/validation frames (`train/`, `val/`) | `datasets/cow_pose` |
| `COWPOSE_RAW` | Uncleaned export, input to step 2 | `datasets/cow_pose_raw` |
| `COWPOSE_EXTERNAL` | External test frames (`test/`) | `datasets/cow_pose_external_test` |
| `COWPOSE_RUNS` | Training outputs | `runs` |
| `COWPOSE_WORK` | Caches (DINOv3 embeddings, t-SNE, predictions) | `work` |

### 2-3. Clean and split

The random split is the `train/` and `val/` folders of the dataset. Step 3
builds the other two:

1. Session-disjoint: 20% of the 95 sessions go to validation (seed 1).
2. The first frame of each session is embedded with DINOv3 ViT-B/16, reduced
   to 32 dimensions with PCA and clustered with K-means (K=9).
3. Every set of held-out clusters that puts 10-20% of the frames in
   validation is ranked by its gap to the training set
   (`results/tables/split_search_gap_10_20.csv`).
4. Cluster-disjoint: every source video in the top-ranked clusters (2 and 6)
   goes to validation.

Step 3 overwrites `configs/splits/`. On the paper's data it reproduces the
frozen files byte for byte, so `git diff configs/splits` stays empty.

### 4. Train

```bash
python train.py --model yolo26m --split cluster_disjoint --seed 1   # one run
bash scripts/pipeline.sh train                                      # all 18
```

`--model` is `yolov8m` or `yolo26m`, and `--split` is `random`,
`cross_session` or `cluster_disjoint`. Every run uses 70 epochs, batch 16,
640 px input, pose loss weight 6.0, COCO-pretrained weights, the Ultralytics
`auto` optimizer (MuSGD, lr 0.01, momentum 0.9) and no horizontal flip.
YOLO26m also clips gradients to norm 1.0. The training log and arguments of
each paper run are in `results/training_runs/`.

### 5-7. Evaluate

Steps 5-7 recompute everything in `results/` from the 18 checkpoints. To
score one checkpoint on the external test set:

```bash
python -m cowpose.eval.eval_external_test --runs w52_yolov8_seed1_clusterdisjoint
```

Paper run IDs map to `(backbone, protocol, seed)` in `cowpose/paths.py`
(`PAPER_RUNS`). Any `--model` argument also accepts a `.pt` path.

### 8. Figures

```bash
bash scripts/pipeline.sh figures               # Figs. 9-14, from results/ only
bash scripts/pipeline.sh figures --with-data   # also Figs. 6-8 (need the images)
```

Figs. 9-14 need only the CSVs shipped in `results/`, so they can be drawn
without any images or GPU. The mapping from paper figure to module is in
[figures/README.md](figures/README.md).

## License

Code is released under the Apache License 2.0 ([LICENSE](LICENSE)). The
annotations and ISU frames are released under CC BY 4.0. Online videos remain
subject to their original hosts' terms.
