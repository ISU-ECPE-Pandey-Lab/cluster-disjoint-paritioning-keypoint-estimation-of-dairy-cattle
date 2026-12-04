"""Derives an objective similar/dissimilar split from a fixed-weight
Similarity Occlusion Index and validates it as a binary classifier
against the incumbent internet/non-internet label.

The Similarity Occlusion Index (SOI) is a convex blend of the two
per-video measurements from build_external_similarity_occlusion_table.py:

    SOI = ALPHA * mean_nn_cosine + (1 - ALPHA) * occlusion_fraction

where occlusion_fraction = occlusion_percent / 100 (so both terms are on a
comparable 0-1 scale) and ALPHA = 2/3 is fixed by hand -- a rounded version
of the 0.664 cosine weight recovered by renormalizing a linear SVM fit on
these two features so its raw-space coefficients sum to 1. Unlike a naive
"alpha*cosine + (1-alpha)*(1-occlusion)" blend, which can only express a
decision boundary with non-negative slope in (occlusion, cosine) space,
blending raw (uninverted) occlusion lets the boundary have *negative*
slope -- because farm/IVD footage scores higher on *both* raw axes than
internet/OVD footage (corr(occlusion_percent, mean_nn_cosine) ~ +0.72).
Both axes are legitimate distributional-resemblance signals: cosine via
nearest-neighbor distance to the training/validation pool, occlusion via
how closely a video's aggregate occlusion statistics match that pool's.

With ALPHA fixed, tau is the threshold that maximizes agreement with the
incumbent label; when the two groups are perfectly separable at this
alpha (as they are here), that reduces to the exact max-margin midpoint
between the lowest-SOI farm video and the highest-SOI internet video.

The equation:

    SOI >= tau  =>  "similar"

Outputs:
  results/tables/external_similarity_disagreements.csv
  results/tables/external_similarity_confusion_matrix.csv
  results/tables/external_similarity_occlusion_per_video.{csv,xlsx}
    (updated in place with soi, objective_label,
    agrees_with_current_label)
  results/external_test_similarity_split.yaml (the durable split
    definition: alpha, tau, accuracy/LOO accuracy, and similar:/
    dissimilar: source lists)

Typical usage example:

    python -m cowpose.eval.build_external_similarity_occlusion_table
    python -m cowpose.eval.derive_similarity_split_thresholds
"""

from __future__ import annotations

from cowpose import paths
import numpy as np
import pandas as pd
import yaml

TABLE_DIR = paths.TABLES
PER_VIDEO_CSV = TABLE_DIR / "external_similarity_occlusion_per_video.csv"
PER_VIDEO_XLSX = TABLE_DIR / "external_similarity_occlusion_per_video.xlsx"
CONFUSION_CSV = TABLE_DIR / "external_similarity_confusion_matrix.csv"
DISAGREE_CSV = TABLE_DIR / "external_similarity_disagreements.csv"
SPLIT_YAML = paths.RESULTS / "external_test_similarity_split.yaml"

ALPHA = 2.0 / 3.0
# Named confounds to call out explicitly in the disagreement report, per
# the external test set notes.
NAMED_CONFOUNDS = {"IMG_3894", "IMG_5564"}

_LABEL_MAP = {"farm": "similar", "internet": "dissimilar"}


def _load_occlusion_detail_cols(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c.startswith("notvis_pct_")]


def choose_tau(soi: np.ndarray, y_farm: np.ndarray) -> tuple[float, float]:
    """Grid-searches the accuracy-maximizing threshold on a fixed SOI.

    Candidates are the midpoints between consecutive sorted SOI values (plus
    the two open-ended extremes), so the search is exhaustive over every
    distinct decision boundary the data can express. Ties are broken by
    preferring the tau closest to 0.5.

    Args:
        soi: (n,) Similarity Occlusion Index values.
        y_farm: (n,) boolean array, True where current_label == "farm".

    Returns:
        Tuple of (best tau, accuracy at that tau).
    """
    sorted_soi = np.sort(soi)
    candidates = np.concatenate((
        [sorted_soi[0] - 1e-6],
        (sorted_soi[:-1] + sorted_soi[1:]) / 2.0,
        [sorted_soi[-1] + 1e-6],
    ))
    best_acc, best_tau = -1.0, None
    for tau in candidates:
        acc = float(((soi >= tau) == y_farm).mean())
        if acc > best_acc or (acc == best_acc and abs(tau - 0.5) < abs(best_tau - 0.5)):
            best_acc, best_tau = acc, float(tau)
    return best_tau, best_acc


def fit_soi(table: pd.DataFrame) -> dict:
    """Computes the fixed-alpha Similarity Occlusion Index and its threshold.

    Returns:
        Dict with `soi` (per-video array), `alpha`, `tau`,
        `train_accuracy`, and `loo_accuracy` (leave-one-out: tau is
        rechosen on the other 41 videos each time, alpha stays fixed).
    """
    occlusion_fraction = (table["occlusion_percent"] / 100.0).to_numpy()
    cosine = table["mean_nn_cosine"].to_numpy()
    y_farm = (table["current_label"] == "farm").to_numpy()

    soi = ALPHA * cosine + (1 - ALPHA) * occlusion_fraction
    tau, train_accuracy = choose_tau(soi, y_farm)

    loo_correct = 0
    for i in range(len(soi)):
        mask = np.ones(len(soi), dtype=bool)
        mask[i] = False
        tau_i, _ = choose_tau(soi[mask], y_farm[mask])
        loo_correct += int((soi[i] >= tau_i) == y_farm[i])
    loo_accuracy = loo_correct / len(soi)

    return {
        "soi": soi, "alpha": ALPHA, "tau": tau,
        "train_accuracy": train_accuracy, "loo_accuracy": loo_accuracy,
    }


def main() -> None:
    if not PER_VIDEO_CSV.exists():
        raise FileNotFoundError(
            f"{PER_VIDEO_CSV} missing; run "
            f"cowpose.eval.build_external_similarity_occlusion_table first"
        )
    table = pd.read_csv(PER_VIDEO_CSV)

    occ_cosine_corr = table["occlusion_percent"].corr(table["mean_nn_cosine"])
    print(f"corr(occlusion_percent, mean_nn_cosine) = {occ_cosine_corr:.3f}")

    fit = fit_soi(table)
    alpha, tau = fit["alpha"], fit["tau"]
    print(f"Similarity Occlusion Index: SOI = {alpha:.4f}*mean_nn_cosine + "
          f"{1 - alpha:.4f}*occlusion_fraction >= {tau:.4f}  =>  similar")
    print(f"train_accuracy={fit['train_accuracy']:.4f}  "
          f"loo_accuracy={fit['loo_accuracy']:.4f}  (n={len(table)})")

    table["soi"] = fit["soi"]
    table["objective_label"] = np.where(
        table["soi"] >= tau, "similar", "dissimilar")
    table["agrees_with_current_label"] = (
        table["objective_label"] == table["current_label"].map(_LABEL_MAP))

    confusion = pd.crosstab(table["current_label"], table["objective_label"])
    confusion = confusion.reindex(index=["farm", "internet"],
                                   columns=["similar", "dissimilar"],
                                   fill_value=0)
    n_agree = int(table["agrees_with_current_label"].sum())
    accuracy = n_agree / len(table)
    print("\nConfusion matrix (current_label rows x objective_label cols):")
    print(confusion.to_string())
    print(f"accuracy = {n_agree}/{len(table)} = {accuracy:.4f}")

    disagreements = table[~table["agrees_with_current_label"]][
        ["source", "source_short", "mean_nn_cosine", "occlusion_percent",
         "soi", "current_label", "objective_label"]
    ].sort_values("source_short")
    print(f"\n{len(disagreements)} disagreement(s):")
    if len(disagreements):
        print(disagreements.to_string(index=False))
    for name in NAMED_CONFOUNDS:
        hit = disagreements[disagreements["source_short"] == name]
        if hit.empty:
            match = table[table["source_short"] == name]
            print(f"  {name}: no disagreement "
                  f"(current={match['current_label'].iloc[0] if len(match) else 'MISSING'}, "
                  f"objective={match['objective_label'].iloc[0] if len(match) else 'MISSING'})")
        else:
            r = hit.iloc[0]
            print(f"  {name}: FLIPS to {r['objective_label']} "
                  f"(cosine={r['mean_nn_cosine']:.3f}, "
                  f"occ_pct={r['occlusion_percent']:.1f})")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    confusion.to_csv(CONFUSION_CSV)
    disagreements.to_csv(DISAGREE_CSV, index=False)

    table.to_csv(PER_VIDEO_CSV, index=False)
    detail_cols = _load_occlusion_detail_cols(table)
    with pd.ExcelWriter(PER_VIDEO_XLSX, engine="openpyxl") as xl:
        summary_cols = ["source", "source_short", "n_frames",
                        "mean_nn_cosine", "median_nn_cosine",
                        "std_nn_cosine", "occlusion_percent", "pct_occluded",
                        "soi", "current_label",
                        "objective_label", "agrees_with_current_label"]
        table[summary_cols].to_excel(xl, sheet_name="per_video", index=False)
        table[["source", "source_short", *detail_cols]].to_excel(
            xl, sheet_name="occlusion_detail", index=False)

    similar_sources = sorted(table[table["objective_label"] == "similar"]["source"])
    dissimilar_sources = sorted(
        table[table["objective_label"] == "dissimilar"]["source"])
    split_def = {
        "method": "soi_fixed_alpha",
        "equation": ("SOI = alpha*mean_nn_cosine + (1-alpha)*occlusion_fraction; "
                     "SOI >= tau => similar"),
        "alpha": alpha,
        "tau": tau,
        "train_accuracy": fit["train_accuracy"],
        "loo_accuracy": fit["loo_accuracy"],
        "occlusion_cosine_correlation": float(occ_cosine_corr),
        "agreement_with_internet_label": accuracy,
        "n_similar": len(similar_sources),
        "n_dissimilar": len(dissimilar_sources),
        "similar": similar_sources,
        "dissimilar": dissimilar_sources,
    }
    SPLIT_YAML.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_YAML.write_text(yaml.safe_dump(split_def, sort_keys=False))

    print(f"\nwrote {CONFUSION_CSV}")
    print(f"wrote {DISAGREE_CSV}")
    print(f"wrote {PER_VIDEO_CSV}")
    print(f"wrote {PER_VIDEO_XLSX}")
    print(f"wrote {SPLIT_YAML}")


if __name__ == "__main__":
    main()
