#!/bin/bash
#
# Regenerates the manuscript figures into figures/output/.
#
# By default only the figures that need nothing beyond results/ are drawn
# (Figs 9-14). Pass --with-data to also draw Figs 6-8, which read the image
# dataset and DINOv3 embeddings (set COWPOSE_DATA / COWPOSE_EXTERNAL first;
# the t-SNE embeddings take ~1 h on one GPU the first time).
#
# Usage: bash figures/make_figures.sh [--with-data]

set -euo pipefail
cd "$(dirname "$0")/.."

run() {
  echo ">> python -m cowpose.figures.$*"
  python -m "cowpose.figures.$1" "${@:2}"
}

run fig09_ap_pckh                  # Fig 9:  AP@0.5 and PCKh@0.5
run plot_pck_curve_with_random     # Fig 10: PCKh vs threshold
run plot_per_keypoint_oks          # Fig 11: visible vs occluded OKS
run fig12_far_near                 # Fig 12: near vs far limbs
run plot_soi_pckh_scatter          # Fig 13: SOI inputs vs PCKh
run plot_soi_vertical              # Fig 14: SOI illustration

if [[ "${1:-}" == "--with-data" ]]; then
  run plot_dataset_stats             # Fig 6a: train/val visibility
  run plot_dataset_stats_external    # Fig 6b: test set visibility
  run render_frame_tsne              # Fig 7a-d: t-SNE per protocol
  run render_frame_tsne_external     # Fig 7: t-SNE with test set
  run plot_split_similarity_findings # Fig 7e: nearest-pair cosine
  run render_cluster_grids    # Fig 8: example frames per cluster
fi
echo "Figures written to figures/output/"
