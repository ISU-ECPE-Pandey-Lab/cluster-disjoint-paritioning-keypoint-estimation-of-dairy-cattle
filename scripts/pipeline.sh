#!/bin/bash
#
# Runs the paper's pipeline one step at a time (see "Pipeline" in README.md).
#
#   1 data       download the public dataset from Zenodo
#   2 clean      raw CVAT export -> cleaned dataset (needs $COWPOSE_RAW)
#   3 split      session-disjoint and cluster-disjoint partitions
#   4 train      18 models: 2 backbones x 3 protocols x 3 seeds
#   5 validate   AP, PCKh and per-keypoint OKS on each validation set
#   6 test       AP and PCKh on the external test set, per source video
#   7 soi        Similarity Occlusion Index and the IVD/OVD scores
#   8 figures    redraw the figures (extra arguments go to make_figures.sh)
#
# Steps 2-3 rewrite configs/splits/; with the paper's data they reproduce the
# frozen files exactly, so `git diff configs/splits` should be empty.
# Steps 5-7 overwrite results/.
#
# Usage:
#   bash scripts/pipeline.sh <step> [args]   # step number or name
#   bash scripts/pipeline.sh 8 --with-data

set -euo pipefail
cd "$(dirname "$0")/.."

run() {
  echo ">> python -m cowpose.$*"
  python -m "cowpose.$1" "${@:2}"
}

step_data() {
  python data/download_dataset.py
}

step_clean() {
  run data.clean_pose_dataset --write
}

step_split() {
  # The random split is the train/ and val/ folders of the dataset itself.
  run data.build_cross_session_split
  run data.export_session_first_frames   # first frame of every session
  run data.cluster_sessions_dinov3
  run data.search_max_gap_split          # rank held-out cluster sets
  run data.build_source_cluster_disjoint_splits
}

step_train() {
  local split model seed
  for split in random cross_session cluster_disjoint; do
    for model in yolov8m yolo26m; do
      for seed in 1 2 3; do
        python train.py --model "${model}" --split "${split}" --seed "${seed}"
      done
    done
  done
}

step_validate() {
  run eval.eval_pckh
  # Per-keypoint OKS by visibility: one YOLO26m/YOLOv8m pair per seed.
  local pk="results/per_keypoint" seed
  local -a session=(w41_yolo26_seed1_crosssession_clean2
                    w44_yolov8_seed1_crosssession_clean2
                    w42_yolo26_seed2_crosssession_clean
                    w45_yolov8_seed2_crosssession_clean
                    w43_yolo26_seed3_crosssession_clean
                    w46_yolov8_seed3_crosssession_clean)
  local -a cluster=(w51_yolo26_seed1_clusterdisjoint
                    w52_yolov8_seed1_clusterdisjoint
                    w53_yolo26_seed2_clusterdisjoint
                    w54_yolov8_seed2_clusterdisjoint
                    w55_yolo26_seed3_clusterdisjoint
                    w56_yolov8_seed3_clusterdisjoint)
  for seed in 1 2 3; do
    local a="${session[2*seed-2]}" b="${session[2*seed-1]}"
    run eval.per_keypoint_eval --data cross_session --model26 "${a}" \
      --model8 "${b}" --out "${pk}/seed${seed}_${a%%_*}_vs_${b%%_*}"
    a="${cluster[2*seed-2]}" b="${cluster[2*seed-1]}"
    run eval.per_keypoint_eval --data cluster_disjoint --model26 "${a}" \
      --model8 "${b}" --out "${pk}/seed${seed}_${a%%_*}_vs_${b%%_*}_cluster"
  done
  run eval.aggregate_per_keypoint_seeds --split cross_session
  run eval.aggregate_per_keypoint_seeds --split cluster_disjoint
  # Near- vs far-side limb OKS (Fig. 12).
  run eval.far_near_oks --in "${pk}/crosssession_3seed/per_keypoint_oks.csv" \
    --out results/far_vs_near_oks.csv
  run eval.far_near_oks --in "${pk}/clusterdisjoint_3seed/per_keypoint_oks.csv" \
    --out results/far_vs_near_oks_cluster.csv
}

step_test() {
  run eval.eval_external_test --cohort three_regimes
  run eval.eval_pckh_per_source --no-cache
  run eval.eval_pckh_per_source --no-cache --backbone yolov8
}

step_soi() {
  # DINOv3 frame embeddings, cached under $COWPOSE_WORK (also draws Fig. 7).
  run figures.render_frame_tsne
  run figures.render_frame_tsne_external
  run eval.compute_frame_split_nn_similarity
  run eval.build_external_similarity_occlusion_table
  run eval.derive_similarity_split_thresholds   # fits tau
  run eval.eval_external_domain --domain similar      # Test set 1 (IVD)
  run eval.eval_external_domain --domain dissimilar   # Test set 2 (OVD)
}

step_figures() {
  bash figures/make_figures.sh "$@"
}

readonly STEPS=(data clean split train validate test soi figures)

main() {
  local step="${1:-}"
  if [[ "${step}" =~ ^[1-8]$ ]]; then
    step="${STEPS[step-1]}"
  fi
  if [[ ! " ${STEPS[*]} " =~ " ${step} " ]]; then
    sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 1
  fi
  "step_${step}" "${@:2}"
}

main "$@"
