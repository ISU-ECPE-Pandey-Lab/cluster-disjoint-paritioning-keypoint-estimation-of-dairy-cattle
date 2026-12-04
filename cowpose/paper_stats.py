"""Statistical tests used by the figures (Figs. 7e and 12).

paired_wilcoxon and mann_whitney return a p-value with a Hodges-Lehmann
effect size and a bootstrap confidence interval; holm applies the
Holm-Bonferroni correction; sig_stars and sig_label turn a p-value into the
marker printed on a figure.

Typical usage example:

    from cowpose.paper_stats import paired_wilcoxon, holm, format_p

    res = paired_wilcoxon(oks_v26, oks_v8)
    ax.set_title(f"{format_p(res['p'])}  median dif {res['median_diff']:+.3f}")
"""
from __future__ import annotations


import numpy as np
from scipy.stats import mannwhitneyu
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# Fixed so bootstrap confidence intervals are reproducible.
RNG_SEED = 20260626


def hl_median_diff(a, b):
    """Returns the Hodges-Lehmann estimator: median of all (a_i - b_j) pairs.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        The median of the pairwise differences a_i - b_j as a float.
    """
    diffs = (np.asarray(a, dtype=float)[:, None]
             - np.asarray(b, dtype=float)[None, :]).ravel()
    return float(np.median(diffs))


def bootstrap_hl_ci(a, b, n_boot=10000, ci=0.95, rng=None):
    """Percentile bootstrap CI for the two-sample Hodges-Lehmann difference.

    Args:
        a: First sample.
        b: Second sample.
        n_boot: Number of bootstrap resamples.
        ci: Central mass of the interval, e.g. 0.95.
        rng: Optional numpy Generator; a seeded one is made when omitted.

    Returns:
        A (lo, hi) tuple of floats.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    est = np.empty(n_boot)
    for i in range(n_boot):
        ai = rng.choice(a, size=len(a), replace=True)
        bi = rng.choice(b, size=len(b), replace=True)
        est[i] = hl_median_diff(ai, bi)
    lo, hi = np.quantile(est, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def _bootstrap_median_ci(diffs, n_boot=10000, ci=0.95, rng=None):
    """Percentile bootstrap CI for the median of a paired-difference vector."""
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)
    diffs = np.asarray(diffs, dtype=float)
    est = np.empty(n_boot)
    for i in range(n_boot):
        est[i] = np.median(rng.choice(diffs, size=len(diffs), replace=True))
    lo, hi = np.quantile(est, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def paired_wilcoxon(a, b, ci=0.95, rng=None):
    """Two-sided Wilcoxon signed-rank test on paired samples a vs b.

    The effect size is the median of the paired differences a_i - b_i with a
    percentile bootstrap CI. Pairs where a_i == b_i are kept for the effect
    size but dropped by scipy for the rank statistic (zero_method="wilcox").
    Pairs with a non-finite member are dropped before anything else, so
    n_pairs is the count of usable pairs.

    Args:
        a: First member of each pair.
        b: Second member of each pair, same length and order as a.
        ci: Central mass of the bootstrap interval.
        rng: Optional numpy Generator.

    Returns:
        Dict with statistic, p, n_pairs, n_nonzero, median_diff, ci_lo, ci_hi.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired_wilcoxon needs equal shapes, got {a.shape} "
                         f"and {b.shape}")
    # A pair with a missing measurement cannot contribute to a paired test.
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    diffs = a - b
    if diffs.size == 0:
        return {"statistic": float("nan"), "p": float("nan"), "n_pairs": 0,
                "n_nonzero": 0, "median_diff": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan")}
    nonzero = diffs[diffs != 0]
    if nonzero.size == 0:
        stat, p = float("nan"), 1.0
    else:
        stat, p = wilcoxon(a, b, alternative="two-sided",
                           zero_method="wilcox")
        stat, p = float(stat), float(p)
    lo, hi = _bootstrap_median_ci(diffs, ci=ci, rng=rng)
    return {
        "statistic": stat,
        "p": p,
        "n_pairs": int(a.size),
        "n_nonzero": int(nonzero.size),
        "median_diff": float(np.median(diffs)),
        "ci_lo": lo,
        "ci_hi": hi,
    }


def mann_whitney(a, b, ci=0.95, rng=None):
    """Two-sided Mann-Whitney U test on independent samples a vs b.

    Effect size is the Hodges-Lehmann estimate of a - b with a two-sample
    bootstrap CI. Intended for the n=3-vs-3 seed contrasts, where the U test
    cannot drop below p=0.1 two-sided and the effect size carries the result.

    Args:
        a: First sample.
        b: Second sample.
        ci: Central mass of the bootstrap interval.
        rng: Optional numpy Generator.

    Returns:
        Dict with u, p, n_a, n_b, hl_diff, ci_lo, ci_hi.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    lo, hi = bootstrap_hl_ci(a, b, ci=ci, rng=rng)
    return {
        "u": float(u),
        "p": float(p),
        "n_a": int(a.size),
        "n_b": int(b.size),
        "hl_diff": hl_median_diff(a, b),
        "ci_lo": lo,
        "ci_hi": hi,
    }


def holm(pvals):
    """Holm-Bonferroni step-down adjustment of a list of p-values.

    Args:
        pvals: Raw p-values in any order.

    Returns:
        A list of adjusted p-values in the original order.
    """
    pvals = list(pvals)
    return list(multipletests(pvals, method="holm")[1])


def format_p(p):
    """Formats a p-value for a figure annotation, ASCII only.

    Args:
        p: The p-value.

    Returns:
        "p < 0.001", "p = 0.032", or "p = 0.12 (n.s.)" for p >= 0.05.
    """
    if p != p:  # NaN
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    if p < 0.05:
        return f"p = {p:.3f}"
    return f"p = {p:.2f} (n.s.)"


def sig_stars(p):
    """Returns the conventional significance marker for a p-value.

    Args:
        p: The p-value.

    Returns:
        "***" (p<0.001), "**" (p<0.01), "*" (p<0.05), or "n.s." otherwise.
    """
    if p != p:  # NaN
        return "n.s."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def sig_label(p):
    """Combined figure annotation: significance stars plus the p-value.

    Pairs sig_stars() with the numeric p in one ASCII string so a bracket
    carries both the conventional marker and the exact value. The p is built
    inline (not via format_p) to avoid doubling the "n.s." tag.

    Args:
        p: The p-value.

    Returns:
        "*** (p < 0.001)", "* (p = 0.032)", "n.s. (p = 0.12)", or
        "n.s. (p = n/a)" for NaN.
    """
    stars = sig_stars(p)
    if p != p:  # NaN
        return f"{stars} (p = n/a)"
    if p < 0.001:
        return f"{stars} (p < 0.001)"
    if p < 0.05:
        return f"{stars} (p = {p:.3f})"
    return f"{stars} (p = {p:.2f})"
