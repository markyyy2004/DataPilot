"""
statistics.py — Statistical Analysis Engine

All numerical results are computed from the data via SciPy.
Nothing is hard-coded.  Every result includes a structured evidence dict
compatible with the Evidence Layer.

Evidence schema (all tests share this base, extended per test)
--------------------------------------------------------------
{
    "test":               str,    # "pearson" | "spearman" | "chi_square" | "ttest" | "anova"
    "variable_1":         str,
    "variable_2":         str,
    "statistic":          float,  # r / chi2 / t / F
    "p_value":            float,
    "p_value_corrected":  float | None,   # set after Bonferroni pass
    "sample_size":        int,
    "alpha":              float,
    "significant":        bool,   # based on raw p_value vs alpha
    "significant_corrected": bool | None,
    "interpretation":     str,
    "assumptions":        [str],
    "warnings":           [str],
    "limitations":        str,
    # Pearson / Spearman only:
    "coefficient":        float,
    # Chi-square only:
    "degrees_of_freedom": int,
    "expected_freq_ok":   bool,
    # T-test only:
    "group_names":        [str, str],
    "group_sizes":        [int, int],
    "group_means":        [float, float],
    # ANOVA only:
    "n_groups":           int,
    "group_means":        {str: float},
    "group_sizes":        {str: int},
}
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_ALPHA = 0.05
MIN_SAMPLE_CORR = 10      # minimum pairwise observations for correlation
MIN_SAMPLE_CHI2 = 20      # minimum observations for chi-square
MIN_EXPECTED_FREQ = 5     # chi-square cell expected freq threshold
MIN_GROUP_SIZE = 5        # minimum per-group n for t-test / ANOVA
MIN_GROUPS_ANOVA = 3      # ANOVA requires at least this many groups
MAX_CHI2_CATS = 30        # skip chi-square if either column has more categories
_LIMITATION_CORR = (
    "Correlation describes the strength of a linear (Pearson) or monotonic "
    "(Spearman) association.  It does not establish causation."
)
_LIMITATION_CHI2 = (
    "Chi-square tests independence in the sample.  A significant result "
    "indicates an association exists but does not explain its direction or cause."
)
_LIMITATION_TTEST = (
    "A significant t-test indicates the observed mean difference is unlikely "
    "under the null hypothesis.  It does not prove causation."
)
_LIMITATION_ANOVA = (
    "ANOVA tests whether at least one group mean differs.  A significant result "
    "does not identify which groups differ or establish causation."
)


# ── Correlation ───────────────────────────────────────────────────────────────

def pearson_correlation(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """
    Pearson correlation between two numerical columns.

    Uses pairwise complete observations.
    """
    paired, warnings = _get_numeric_pair(df, col_a, col_b)
    if paired is None:
        return _error_result("pearson", col_a, col_b, alpha,
                             "Could not obtain numeric data for both columns.", warnings)

    n = len(paired)
    if n < MIN_SAMPLE_CORR:
        warnings.append(
            f"Only {n} pairwise complete observations — results may be unreliable "
            f"(minimum recommended: {MIN_SAMPLE_CORR})."
        )
        if n < 3:
            return _error_result("pearson", col_a, col_b, alpha,
                                 f"Insufficient data: {n} observations (need ≥ 3).", warnings)

    try:
        r, p = stats.pearsonr(paired[col_a], paired[col_b])
    except Exception as exc:
        return _error_result("pearson", col_a, col_b, alpha, str(exc), warnings)

    assumptions = [
        "Both variables should be continuous and approximately normally distributed.",
        "The relationship between variables should be linear.",
        f"Pairwise complete observations used: n = {n}.",
    ]
    # Warn if either column is skewed
    for col in (col_a, col_b):
        skew = float(stats.skew(paired[col].values))
        if abs(skew) > 1.0:
            warnings.append(
                f"'{col}' is skewed (skewness = {skew:.2f}). "
                "Consider Spearman correlation as an alternative."
            )

    return {
        "test": "pearson",
        "variable_1": col_a,
        "variable_2": col_b,
        "coefficient": _safe(r),
        "statistic": _safe(r),
        "p_value": _safe(p),
        "p_value_corrected": None,
        "sample_size": n,
        "alpha": alpha,
        "significant": bool(p < alpha),
        "significant_corrected": None,
        "interpretation": _interpret_correlation(r, p, alpha),
        "assumptions": assumptions,
        "warnings": warnings,
        "limitations": _LIMITATION_CORR,
        "error": None,
    }


def spearman_correlation(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """
    Spearman rank correlation between two columns (numerical or ordinal).
    """
    paired, warnings = _get_numeric_pair(df, col_a, col_b)
    if paired is None:
        return _error_result("spearman", col_a, col_b, alpha,
                             "Could not obtain numeric data for both columns.", warnings)

    n = len(paired)
    if n < MIN_SAMPLE_CORR:
        warnings.append(
            f"Only {n} pairwise complete observations — results may be unreliable."
        )
        if n < 3:
            return _error_result("spearman", col_a, col_b, alpha,
                                 f"Insufficient data: {n} observations (need ≥ 3).", warnings)

    try:
        rho, p = stats.spearmanr(paired[col_a], paired[col_b])
    except Exception as exc:
        return _error_result("spearman", col_a, col_b, alpha, str(exc), warnings)

    assumptions = [
        "Variables should be at least ordinal.",
        "Spearman measures monotonic (not necessarily linear) association.",
        f"Pairwise complete observations used: n = {n}.",
    ]

    return {
        "test": "spearman",
        "variable_1": col_a,
        "variable_2": col_b,
        "coefficient": _safe(rho),
        "statistic": _safe(rho),
        "p_value": _safe(p),
        "p_value_corrected": None,
        "sample_size": n,
        "alpha": alpha,
        "significant": bool(p < alpha),
        "significant_corrected": None,
        "interpretation": _interpret_correlation(rho, p, alpha),
        "assumptions": assumptions,
        "warnings": warnings,
        "limitations": _LIMITATION_CORR,
        "error": None,
    }


def run_correlation(
    df: pd.DataFrame,
    numerical_cols: list[str] | None = None,
    method: str = "pearson",
    alpha: float = DEFAULT_ALPHA,
) -> list[dict]:
    """
    Run pairwise correlation for all combinations of numerical_cols.

    Parameters
    ----------
    numerical_cols : defaults to all numeric columns in df
    method         : "pearson" or "spearman"

    Returns
    -------
    List of result dicts (one per column pair, no self-pairs, no duplicates).
    """
    if numerical_cols is None:
        numerical_cols = df.select_dtypes(include="number").columns.tolist()

    fn = pearson_correlation if method == "pearson" else spearman_correlation
    results: list[dict] = []
    for i, col_a in enumerate(numerical_cols):
        for col_b in numerical_cols[i + 1:]:
            results.append(fn(df, col_a, col_b, alpha))
    return results


# ── Chi-Square ────────────────────────────────────────────────────────────────

def run_chi_square(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """
    Chi-square test of independence between two categorical columns.

    Validates: minimum sample size, expected cell frequencies.
    """
    warnings: list[str] = []
    base = {"test": "chi_square", "variable_1": col_a, "variable_2": col_b,
            "alpha": alpha}

    for col in (col_a, col_b):
        if col not in df.columns:
            return {**base, **_err(f"Column '{col}' not found.")}

    # Drop rows where either column is null
    subset = df[[col_a, col_b]].dropna()
    n_dropped = len(df) - len(subset)
    if n_dropped:
        warnings.append(f"{n_dropped} row(s) excluded due to missing values.")

    n = len(subset)
    if n < MIN_SAMPLE_CHI2:
        return {**base, **_err(
            f"Only {n} complete observations (minimum {MIN_SAMPLE_CHI2}).", warnings)}

    n_cats_a = subset[col_a].nunique()
    n_cats_b = subset[col_b].nunique()
    if n_cats_a > MAX_CHI2_CATS or n_cats_b > MAX_CHI2_CATS:
        return {**base, **_err(
            f"Too many categories ({n_cats_a} × {n_cats_b}). "
            f"Chi-square is unreliable above {MAX_CHI2_CATS} categories.", warnings)}

    if n_cats_a < 2 or n_cats_b < 2:
        return {**base, **_err(
            "Each variable must have at least 2 categories.", warnings)}

    contingency = pd.crosstab(subset[col_a], subset[col_b])

    try:
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
    except Exception as exc:
        return {**base, **_err(str(exc), warnings)}

    # Check expected frequency assumption
    pct_low = float((expected < MIN_EXPECTED_FREQ).mean())
    freq_ok = pct_low == 0.0
    if not freq_ok:
        warnings.append(
            f"{pct_low * 100:.0f}% of expected cell frequencies are below "
            f"{MIN_EXPECTED_FREQ}. Chi-square results may be unreliable. "
            "Consider collapsing rare categories."
        )

    significant = bool(p < alpha)
    if significant:
        interp = (
            f"A statistically significant association was observed between "
            f"'{col_a}' and '{col_b}' (χ²({dof}) = {chi2:.3f}, "
            f"p = {p:.4g} < α = {alpha}), under the assumptions of this test."
        )
    else:
        interp = (
            f"The analysis did not provide sufficient evidence of a statistically "
            f"significant association between '{col_a}' and '{col_b}' at α = {alpha} "
            f"(χ²({dof}) = {chi2:.3f}, p = {p:.4g})."
        )

    return {
        "test": "chi_square",
        "variable_1": col_a,
        "variable_2": col_b,
        "statistic": _safe(chi2),
        "degrees_of_freedom": int(dof),
        "p_value": _safe(p),
        "p_value_corrected": None,
        "sample_size": n,
        "n_categories_a": int(n_cats_a),
        "n_categories_b": int(n_cats_b),
        "expected_freq_ok": freq_ok,
        "alpha": alpha,
        "significant": significant,
        "significant_corrected": None,
        "interpretation": interp,
        "assumptions": [
            "Variables should be categorical (nominal or ordinal).",
            "Observations should be independent.",
            "Expected cell frequency ≥ 5 in at least 80% of cells (ideally all).",
            f"Complete observations used: n = {n}.",
        ],
        "warnings": warnings,
        "limitations": _LIMITATION_CHI2,
        "error": None,
    }


# ── T-Test ────────────────────────────────────────────────────────────────────

def run_ttest(
    df: pd.DataFrame,
    num_col: str,
    group_col: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """
    Independent two-sample Welch's t-test.

    group_col must have exactly 2 distinct non-null groups.
    """
    warnings: list[str] = []
    base = {"test": "ttest", "variable_1": num_col, "variable_2": group_col,
            "alpha": alpha}

    for col in (num_col, group_col):
        if col not in df.columns:
            return {**base, **_err(f"Column '{col}' not found.")}

    subset = df[[num_col, group_col]].copy()
    subset[num_col] = pd.to_numeric(subset[num_col], errors="coerce")
    n_dropped = subset[num_col].isnull().sum() + subset[group_col].isnull().sum()
    subset = subset.dropna()
    if n_dropped:
        warnings.append(f"{n_dropped} observation(s) excluded due to missing values.")

    groups = subset[group_col].unique().tolist()
    if len(groups) != 2:
        return {**base, **_err(
            f"T-test requires exactly 2 groups; found {len(groups)}: {groups}. "
            "Use ANOVA for 3 or more groups.", warnings)}

    g1 = subset.loc[subset[group_col] == groups[0], num_col].values
    g2 = subset.loc[subset[group_col] == groups[1], num_col].values

    for gname, gdata in zip(groups, (g1, g2)):
        if len(gdata) < MIN_GROUP_SIZE:
            warnings.append(
                f"Group '{gname}' has only {len(gdata)} observations "
                f"(recommended minimum: {MIN_GROUP_SIZE})."
            )

    # Levene's test for equal variances — just warn, still run Welch's
    if len(g1) >= 3 and len(g2) >= 3:
        _, p_levene = stats.levene(g1, g2)
        if p_levene < 0.05:
            warnings.append(
                f"Levene's test suggests unequal variances (p = {p_levene:.4g}). "
                "Welch's t-test (which does not assume equal variances) is used."
            )

    try:
        t_stat, p = stats.ttest_ind(g1, g2, equal_var=False)  # Welch's
    except Exception as exc:
        return {**base, **_err(str(exc), warnings)}

    significant = bool(p < alpha)
    m1, m2 = float(np.mean(g1)), float(np.mean(g2))
    direction = "higher" if m1 > m2 else "lower"
    if significant:
        interp = (
            f"A statistically significant difference was observed in '{num_col}' "
            f"between '{groups[0]}' (mean = {m1:.4g}) and '{groups[1]}' "
            f"(mean = {m2:.4g}), with '{groups[0]}' being {direction} "
            f"(t = {t_stat:.3f}, p = {p:.4g} < α = {alpha})."
        )
    else:
        interp = (
            f"The analysis did not provide sufficient evidence of a statistically "
            f"significant difference in '{num_col}' between '{groups[0]}' "
            f"(mean = {m1:.4g}) and '{groups[1]}' (mean = {m2:.4g}) "
            f"at α = {alpha} (t = {t_stat:.3f}, p = {p:.4g})."
        )

    return {
        "test": "ttest",
        "variable_1": num_col,
        "variable_2": group_col,
        "statistic": _safe(t_stat),
        "p_value": _safe(p),
        "p_value_corrected": None,
        "sample_size": int(len(g1) + len(g2)),
        "group_names": [str(g) for g in groups],
        "group_sizes": [int(len(g1)), int(len(g2))],
        "group_means": [_safe(m1), _safe(m2)],
        "alpha": alpha,
        "significant": significant,
        "significant_corrected": None,
        "interpretation": interp,
        "assumptions": [
            "Numerical variable should be continuous.",
            "Observations in each group should be independent.",
            "Welch's t-test is used (does not assume equal variances).",
            f"Complete observations used: n = {len(g1) + len(g2)}.",
        ],
        "warnings": warnings,
        "limitations": _LIMITATION_TTEST,
        "error": None,
    }


# ── ANOVA ─────────────────────────────────────────────────────────────────────

def run_anova(
    df: pd.DataFrame,
    num_col: str,
    group_col: str,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    """
    One-way ANOVA comparing a numerical variable across 3+ groups.
    """
    warnings: list[str] = []
    base = {"test": "anova", "variable_1": num_col, "variable_2": group_col,
            "alpha": alpha}

    for col in (num_col, group_col):
        if col not in df.columns:
            return {**base, **_err(f"Column '{col}' not found.")}

    subset = df[[num_col, group_col]].copy()
    subset[num_col] = pd.to_numeric(subset[num_col], errors="coerce")
    n_dropped = subset.isnull().any(axis=1).sum()
    subset = subset.dropna()
    if n_dropped:
        warnings.append(f"{n_dropped} observation(s) excluded due to missing values.")

    groups_present = subset[group_col].unique().tolist()
    n_groups = len(groups_present)

    if n_groups < MIN_GROUPS_ANOVA:
        return {**base, **_err(
            f"ANOVA requires ≥ {MIN_GROUPS_ANOVA} groups; found {n_groups}. "
            "Use a t-test for 2 groups.", warnings)}

    group_arrays: list[np.ndarray] = []
    group_means: dict[str, float] = {}
    group_sizes: dict[str, int] = {}

    for g in groups_present:
        gdata = subset.loc[subset[group_col] == g, num_col].values
        if len(gdata) < MIN_GROUP_SIZE:
            warnings.append(
                f"Group '{g}' has only {len(gdata)} observations "
                f"(recommended minimum: {MIN_GROUP_SIZE})."
            )
        group_arrays.append(gdata)
        group_means[str(g)] = _safe(float(np.mean(gdata)))
        group_sizes[str(g)] = int(len(gdata))

    try:
        f_stat, p = stats.f_oneway(*group_arrays)
    except Exception as exc:
        return {**base, **_err(str(exc), warnings)}

    n_total = int(len(subset))
    significant = bool(p < alpha)
    if significant:
        interp = (
            f"A statistically significant difference in '{num_col}' was observed "
            f"across the {n_groups} groups of '{group_col}' "
            f"(F = {f_stat:.3f}, p = {p:.4g} < α = {alpha}). "
            "At least one group mean is likely different from the others, "
            "though post-hoc testing would be required to identify which pairs differ."
        )
    else:
        interp = (
            f"The analysis did not provide sufficient evidence of a statistically "
            f"significant difference in '{num_col}' across the groups of '{group_col}' "
            f"at α = {alpha} (F = {f_stat:.3f}, p = {p:.4g})."
        )

    return {
        "test": "anova",
        "variable_1": num_col,
        "variable_2": group_col,
        "statistic": _safe(f_stat),
        "p_value": _safe(p),
        "p_value_corrected": None,
        "sample_size": n_total,
        "n_groups": n_groups,
        "group_means": group_means,
        "group_sizes": group_sizes,
        "alpha": alpha,
        "significant": significant,
        "significant_corrected": None,
        "interpretation": interp,
        "assumptions": [
            "Numerical variable should be continuous.",
            "Observations should be independent.",
            "Residuals should be approximately normally distributed.",
            "Homogeneity of variance across groups is assumed (Levene's test not applied here).",
            f"Complete observations used: n = {n_total}.",
        ],
        "warnings": warnings,
        "limitations": _LIMITATION_ANOVA,
        "error": None,
    }


# ── Auto-analysis ─────────────────────────────────────────────────────────────

# Caps to prevent combinatorial explosion in large datasets
_MAX_CORR_PAIRS = 15
_MAX_CHI2_PAIRS = 10
_MAX_GROUP_TESTS = 15   # total t-test + anova combined


def auto_statistical_analysis(
    df: pd.DataFrame,
    profile: dict,
    alpha: float = DEFAULT_ALPHA,
    apply_correction: bool = True,
) -> dict:
    """
    Run all applicable statistical tests automatically.

    Returns
    -------
    {
        "pearson":   [result, ...],
        "spearman":  [result, ...],
        "chi_square":[result, ...],
        "ttest":     [result, ...],
        "anova":     [result, ...],
        "alpha":     float,
        "correction":"bonferroni" | None,
        "n_tests":   int,
        "findings":  [finding_dict, ...]
    }
    """
    num_cols: list[str] = profile.get("numerical_cols", [])
    cat_cols: list[str] = profile.get("categorical_cols", [])

    pearson_results: list[dict] = []
    spearman_results: list[dict] = []
    chi2_results: list[dict] = []
    ttest_results: list[dict] = []
    anova_results: list[dict] = []

    # ── Pairwise correlations ─────────────────────────────────────────────
    num_pairs = [(a, b) for i, a in enumerate(num_cols)
                 for b in num_cols[i + 1:]][:_MAX_CORR_PAIRS]
    for col_a, col_b in num_pairs:
        pearson_results.append(pearson_correlation(df, col_a, col_b, alpha))
        spearman_results.append(spearman_correlation(df, col_a, col_b, alpha))

    # ── Chi-square ────────────────────────────────────────────────────────
    cat_pairs = [(a, b) for i, a in enumerate(cat_cols)
                 for b in cat_cols[i + 1:]][:_MAX_CHI2_PAIRS]
    for col_a, col_b in cat_pairs:
        chi2_results.append(run_chi_square(df, col_a, col_b, alpha))

    # ── T-tests and ANOVA ─────────────────────────────────────────────────
    group_test_count = 0
    for cat_col in cat_cols:
        if group_test_count >= _MAX_GROUP_TESTS:
            break
        n_groups = df[cat_col].nunique(dropna=True)
        for num_col in num_cols:
            if group_test_count >= _MAX_GROUP_TESTS:
                break
            if n_groups == 2:
                ttest_results.append(run_ttest(df, num_col, cat_col, alpha))
            elif n_groups >= MIN_GROUPS_ANOVA:
                anova_results.append(run_anova(df, num_col, cat_col, alpha))
            group_test_count += 1

    # ── Bonferroni correction ─────────────────────────────────────────────
    all_results = (pearson_results + spearman_results + chi2_results
                   + ttest_results + anova_results)
    valid = [r for r in all_results if r.get("error") is None]
    correction_applied = None

    if apply_correction and len(valid) > 1:
        all_results = _apply_bonferroni(all_results, alpha)
        correction_applied = "bonferroni"

    # Re-split after correction
    def _split(test_name, results):
        return [r for r in results if r.get("test") == test_name]

    all_results_flat = all_results
    pearson_results  = _split("pearson",    all_results_flat)
    spearman_results = _split("spearman",   all_results_flat)
    chi2_results     = _split("chi_square", all_results_flat)
    ttest_results    = _split("ttest",      all_results_flat)
    anova_results    = _split("anova",      all_results_flat)

    findings = statistical_findings(all_results_flat, alpha)

    return {
        "pearson":    pearson_results,
        "spearman":   spearman_results,
        "chi_square": chi2_results,
        "ttest":      ttest_results,
        "anova":      anova_results,
        "alpha":      alpha,
        "correction": correction_applied,
        "n_tests":    len(valid),
        "findings":   findings,
    }


def _apply_bonferroni(results: list[dict], alpha: float) -> list[dict]:
    """
    Apply Bonferroni correction in-place-style (returns new list).

    p_corrected = min(p * n_tests, 1.0)
    significant_corrected = p_corrected < alpha
    With n=1 the correction is a no-op but p_value_corrected is still set.
    """
    valid = [r for r in results if r.get("error") is None and r.get("p_value") is not None]
    n = max(len(valid), 1)   # avoid div-by-zero; n=1 → no inflation

    updated: list[dict] = []
    for r in results:
        r = dict(r)  # shallow copy
        if r.get("error") is None and r.get("p_value") is not None:
            p_corr = min(float(r["p_value"]) * n, 1.0)
            r["p_value_corrected"] = round(p_corr, 8)
            r["significant_corrected"] = bool(p_corr < alpha)
        updated.append(r)
    return updated


def statistical_findings(
    all_results: list[dict],
    alpha: float = DEFAULT_ALPHA,
) -> list[dict]:
    """
    Summarise the most interesting statistically significant results.

    Returns a list of finding dicts suitable for the Evidence Layer.
    """
    findings: list[dict] = []

    for r in all_results:
        if r.get("error"):
            continue
        sig = r.get("significant_corrected") if r.get("significant_corrected") is not None \
              else r.get("significant", False)
        if not sig:
            continue

        test = r["test"]
        if test in ("pearson", "spearman"):
            coeff = r.get("coefficient", 0)
            findings.append({
                "type": "significant_correlation",
                "test": test,
                "variable_1": r["variable_1"],
                "variable_2": r["variable_2"],
                "value": coeff,
                "p_value": r["p_value"],
                "message": (
                    f"'{r['variable_1']}' and '{r['variable_2']}': "
                    f"{r['interpretation']} "
                    f"(r = {coeff:.3f}, p = {r['p_value']:.4g})."
                ),
                "severity": "strong" if abs(coeff) >= 0.6 else "info",
            })
        elif test == "chi_square":
            findings.append({
                "type": "significant_association",
                "test": "chi_square",
                "variable_1": r["variable_1"],
                "variable_2": r["variable_2"],
                "p_value": r["p_value"],
                "message": r["interpretation"],
                "severity": "info",
            })
        elif test == "ttest":
            findings.append({
                "type": "significant_group_difference",
                "test": "ttest",
                "variable_1": r["variable_1"],
                "variable_2": r["variable_2"],
                "group_names": r.get("group_names", []),
                "group_means": r.get("group_means", []),
                "p_value": r["p_value"],
                "message": r["interpretation"],
                "severity": "info",
            })
        elif test == "anova":
            findings.append({
                "type": "significant_group_difference",
                "test": "anova",
                "variable_1": r["variable_1"],
                "variable_2": r["variable_2"],
                "n_groups": r.get("n_groups"),
                "p_value": r["p_value"],
                "message": r["interpretation"],
                "severity": "info",
            })

    # Sort: strongest effect / smallest p-value first
    findings.sort(key=lambda f: f.get("p_value", 1.0))
    return findings


# ── Private helpers ────────────────────────────────────────────────────────────

def _get_numeric_pair(
    df: pd.DataFrame, col_a: str, col_b: str
) -> tuple[pd.DataFrame | None, list[str]]:
    """Return a two-column DataFrame with pairwise complete numeric rows."""
    warnings: list[str] = []
    for col in (col_a, col_b):
        if col not in df.columns:
            warnings.append(f"Column '{col}' not found.")
            return None, warnings

    paired = df[[col_a, col_b]].copy()
    paired[col_a] = pd.to_numeric(paired[col_a], errors="coerce")
    paired[col_b] = pd.to_numeric(paired[col_b], errors="coerce")
    n_before = len(paired)
    paired = paired.dropna()
    n_dropped = n_before - len(paired)
    if n_dropped:
        warnings.append(f"{n_dropped} row(s) excluded (missing or non-numeric values).")

    if paired[col_a].nunique() < 2:
        warnings.append(f"'{col_a}' has fewer than 2 unique values — correlation is undefined.")
        return None, warnings
    if paired[col_b].nunique() < 2:
        warnings.append(f"'{col_b}' has fewer than 2 unique values — correlation is undefined.")
        return None, warnings

    return paired, warnings


def _interpret_correlation(r: float, p: float, alpha: float) -> str:
    abs_r = abs(r)
    direction = "positive" if r > 0 else "negative"
    if abs_r >= 0.9:
        strength = "very strong"
    elif abs_r >= 0.7:
        strength = "strong"
    elif abs_r >= 0.5:
        strength = "moderate"
    elif abs_r >= 0.3:
        strength = "weak"
    else:
        strength = "negligible"

    sig_text = (
        f"statistically significant (p = {p:.4g} < α = {alpha})"
        if p < alpha
        else f"not statistically significant at α = {alpha} (p = {p:.4g})"
    )
    return (
        f"A {strength} {direction} association was observed (r = {r:.4f}), "
        f"which is {sig_text}."
    )


def _safe(value: Any) -> float | None:
    try:
        f = float(value)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 8)
    except (TypeError, ValueError):
        return None


def _err(message: str, warnings: list[str] | None = None) -> dict:
    return {
        "statistic": None,
        "p_value": None,
        "p_value_corrected": None,
        "sample_size": 0,
        "significant": False,
        "significant_corrected": None,
        "interpretation": f"Test could not be performed: {message}",
        "assumptions": [],
        "warnings": warnings or [],
        "limitations": "",
        "error": message,
    }


def _error_result(
    test: str, col_a: str, col_b: str, alpha: float,
    message: str, warnings: list[str]
) -> dict:
    return {
        "test": test,
        "variable_1": col_a,
        "variable_2": col_b,
        "coefficient": None,
        "statistic": None,
        "p_value": None,
        "p_value_corrected": None,
        "sample_size": 0,
        "alpha": alpha,
        "significant": False,
        "significant_corrected": None,
        "interpretation": f"Test could not be performed: {message}",
        "assumptions": [],
        "warnings": warnings,
        "limitations": "",
        "error": message,
    }
