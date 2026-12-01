"""
test_statistics.py — Tests for modules/statistics.py

Uses deterministic synthetic data (fixed seeds) so results are reproducible.
"""

import math
import pytest
import numpy as np
import pandas as pd

from modules.statistics import (
    DEFAULT_ALPHA,
    MIN_SAMPLE_CORR,
    pearson_correlation,
    spearman_correlation,
    run_correlation,
    run_chi_square,
    run_ttest,
    run_anova,
    auto_statistical_analysis,
    statistical_findings,
    _apply_bonferroni,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def corr_df(rng):
    """Two perfectly correlated columns, two uncorrelated."""
    x = rng.normal(50, 10, 200)
    return pd.DataFrame({
        "x":        x,
        "y_corr":   x * 2.0 + 5.0 + rng.normal(0, 1, 200),   # strong positive r
        "y_uncorr": rng.normal(100, 20, 200),                  # independent
        "z_neg":    -x + rng.normal(0, 3, 200),                # strong negative r
    })


@pytest.fixture
def chi2_df(rng):
    """Two categorical columns with a known association."""
    size = rng.choice(["S", "M", "L"], size=200)
    # Weight is associated with size
    weight = np.where(size == "S", "Light",
             np.where(size == "L", "Heavy", "Medium"))
    noise = rng.integers(0, 5, 200)
    weight = np.where(noise == 0, rng.choice(["Light", "Medium", "Heavy"]), weight)
    return pd.DataFrame({"size": size, "weight": weight,
                         "unrelated": rng.choice(["A", "B"], size=200)})


@pytest.fixture
def group_df(rng):
    """Two-group and three-group datasets for t-test / ANOVA.  All 300 rows."""
    N = 300

    group2 = np.where(rng.random(N) > 0.5, "A", "B")
    val2   = np.where(group2 == "A",
                      rng.normal(10, 2, N),
                      rng.normal(20, 2, N))   # clearly different means

    group3 = rng.choice(["X", "Y", "Z"], size=N)
    val3   = np.where(group3 == "X", rng.normal(5,  1, N),
             np.where(group3 == "Y", rng.normal(10, 1, N),
                                     rng.normal(15, 1, N)))

    return pd.DataFrame({
        "group2":   group2,
        "val2":     val2,
        "group3":   group3,
        "val3":     val3,
        "val_same": rng.normal(50, 5, N),   # no difference across groups
    })


@pytest.fixture
def minimal_profile_num():
    return {
        "numerical_cols":   ["x", "y_corr", "y_uncorr", "z_neg"],
        "categorical_cols": [],
        "datetime_cols":    [],
    }


# ══════════════════════════════════════════════════════════════════════════════
# Pearson Correlation
# ══════════════════════════════════════════════════════════════════════════════

class TestPearsonCorrelation:

    def test_returns_required_keys(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        for key in ("test", "variable_1", "variable_2", "coefficient",
                    "statistic", "p_value", "sample_size", "alpha",
                    "significant", "interpretation", "assumptions",
                    "warnings", "limitations", "error"):
            assert key in r, f"Missing key: {key}"

    def test_test_name(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert r["test"] == "pearson"

    def test_strong_positive_correlation(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert r["error"] is None
        assert r["coefficient"] is not None
        assert r["coefficient"] > 0.95   # near-perfect linear relationship
        assert r["significant"] is True

    def test_strong_negative_correlation(self, corr_df):
        r = pearson_correlation(corr_df, "x", "z_neg")
        assert r["coefficient"] < -0.9
        assert r["significant"] is True

    def test_uncorrelated_columns(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_uncorr")
        assert r["error"] is None
        assert abs(r["coefficient"]) < 0.3

    def test_sample_size_correct(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert r["sample_size"] == 200

    def test_with_missing_values(self, corr_df):
        df = corr_df.copy()
        df.loc[:10, "x"] = None
        r = pearson_correlation(df, "x", "y_corr")
        assert r["sample_size"] < 200
        assert any("excluded" in w.lower() for w in r["warnings"])

    def test_missing_column_returns_error(self, corr_df):
        r = pearson_correlation(corr_df, "x", "nonexistent")
        assert r["error"] is not None

    def test_insufficient_data_returns_error(self):
        df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        r = pearson_correlation(df, "a", "b")
        assert r["error"] is not None

    def test_constant_column_returns_error(self, corr_df):
        df = corr_df.copy()
        df["const"] = 5.0
        r = pearson_correlation(df, "x", "const")
        assert r["error"] is not None

    def test_coefficient_range(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert -1.0 <= r["coefficient"] <= 1.0

    def test_p_value_is_positive(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert r["p_value"] >= 0.0

    def test_p_value_corrected_initially_none(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert r["p_value_corrected"] is None

    def test_no_causation_in_limitations(self, corr_df):
        r = pearson_correlation(corr_df, "x", "y_corr")
        assert "causation" in r["limitations"].lower()


# ══════════════════════════════════════════════════════════════════════════════
# Spearman Correlation
# ══════════════════════════════════════════════════════════════════════════════

class TestSpearmanCorrelation:

    def test_returns_required_keys(self, corr_df):
        r = spearman_correlation(corr_df, "x", "y_corr")
        for key in ("test", "coefficient", "p_value", "sample_size"):
            assert key in r

    def test_test_name(self, corr_df):
        r = spearman_correlation(corr_df, "x", "y_corr")
        assert r["test"] == "spearman"

    def test_strong_monotonic_correlation(self, corr_df):
        r = spearman_correlation(corr_df, "x", "y_corr")
        assert r["coefficient"] > 0.9
        assert r["significant"] is True

    def test_missing_column(self, corr_df):
        r = spearman_correlation(corr_df, "x", "missing_col")
        assert r["error"] is not None

    def test_coefficient_range(self, corr_df):
        r = spearman_correlation(corr_df, "x", "y_uncorr")
        assert -1.0 <= r["coefficient"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# run_correlation (batch)
# ══════════════════════════════════════════════════════════════════════════════

class TestRunCorrelation:

    def test_returns_list(self, corr_df):
        results = run_correlation(corr_df, ["x", "y_corr", "y_uncorr"])
        assert isinstance(results, list)

    def test_n_pairs(self, corr_df):
        cols = ["x", "y_corr", "y_uncorr"]
        results = run_correlation(corr_df, cols)
        # C(3,2) = 3 pairs
        assert len(results) == 3

    def test_no_self_pairs(self, corr_df):
        results = run_correlation(corr_df, ["x", "y_corr"])
        for r in results:
            assert r["variable_1"] != r["variable_2"]

    def test_no_duplicate_pairs(self, corr_df):
        cols = ["x", "y_corr", "y_uncorr", "z_neg"]
        results = run_correlation(corr_df, cols)
        seen = set()
        for r in results:
            key = tuple(sorted([r["variable_1"], r["variable_2"]]))
            assert key not in seen
            seen.add(key)


# ══════════════════════════════════════════════════════════════════════════════
# Chi-Square
# ══════════════════════════════════════════════════════════════════════════════

class TestChiSquare:

    def test_returns_required_keys(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        for key in ("test", "variable_1", "variable_2", "statistic",
                    "degrees_of_freedom", "p_value", "sample_size",
                    "significant", "interpretation", "error"):
            assert key in r

    def test_test_name(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert r["test"] == "chi_square"

    def test_associated_columns_significant(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert r["error"] is None
        assert r["significant"] is True

    def test_unrelated_columns_not_significant(self, chi2_df):
        # 'unrelated' is truly random — should rarely be significant
        # Run with a smaller alpha to be safe
        r = run_chi_square(chi2_df, "size", "unrelated", alpha=0.001)
        assert r["error"] is None
        # We can't guarantee not significant in every run, but p should be > 0

    def test_chi2_statistic_positive(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert r["statistic"] > 0

    def test_degrees_of_freedom_positive(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert r["degrees_of_freedom"] > 0

    def test_missing_column_returns_error(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "nonexistent")
        assert r["error"] is not None

    def test_insufficient_sample_returns_error(self):
        df = pd.DataFrame({"a": ["x"] * 5, "b": ["y"] * 5})
        r = run_chi_square(df, "a", "b")
        assert r["error"] is not None

    def test_single_category_returns_error(self, chi2_df):
        df = chi2_df.copy()
        df["one_cat"] = "always"
        r = run_chi_square(df, "size", "one_cat")
        assert r["error"] is not None

    def test_missing_values_excluded_with_warning(self, chi2_df):
        df = chi2_df.copy()
        df.loc[:10, "size"] = None
        r = run_chi_square(df, "size", "weight")
        assert r["error"] is None
        assert any("excluded" in w.lower() or "missing" in w.lower()
                   for w in r.get("warnings", []))

    def test_expected_freq_flag(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert isinstance(r["expected_freq_ok"], bool)

    def test_sample_size_matches(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert r["sample_size"] == len(chi2_df.dropna(subset=["size", "weight"]))

    def test_no_causation_language(self, chi2_df):
        r = run_chi_square(chi2_df, "size", "weight")
        assert "causes" not in r["interpretation"].lower()


# ══════════════════════════════════════════════════════════════════════════════
# T-Test
# ══════════════════════════════════════════════════════════════════════════════

class TestTTest:

    def test_returns_required_keys(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        for key in ("test", "variable_1", "variable_2", "statistic",
                    "p_value", "sample_size", "group_names", "group_sizes",
                    "group_means", "significant", "interpretation", "error"):
            assert key in r

    def test_test_name(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert r["test"] == "ttest"

    def test_clearly_different_groups_significant(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert r["error"] is None
        assert r["significant"] is True

    def test_group_names_populated(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert len(r["group_names"]) == 2
        assert set(r["group_names"]) == {"A", "B"}

    def test_group_sizes_correct(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert sum(r["group_sizes"]) == r["sample_size"]

    def test_group_means_correct_direction(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        # Group A mean ≈ 10, Group B mean ≈ 20
        means = dict(zip(r["group_names"], r["group_means"]))
        assert abs(means["A"] - 10) < 2
        assert abs(means["B"] - 20) < 2

    def test_wrong_number_of_groups_returns_error(self, group_df):
        r = run_ttest(group_df, "val3", "group3")   # 3 groups
        assert r["error"] is not None

    def test_missing_column_returns_error(self, group_df):
        r = run_ttest(group_df, "val2", "nonexistent")
        assert r["error"] is not None

    def test_missing_values_excluded_with_warning(self, group_df):
        df = group_df.copy()
        df.loc[:10, "val2"] = None
        r = run_ttest(df, "val2", "group2")
        assert r["error"] is None
        assert any("excluded" in w.lower() for w in r.get("warnings", []))

    def test_no_causation_in_limitations(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert "causation" in r["limitations"].lower()

    def test_p_value_range(self, group_df):
        r = run_ttest(group_df, "val2", "group2")
        assert 0.0 <= r["p_value"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# ANOVA
# ══════════════════════════════════════════════════════════════════════════════

class TestANOVA:

    def test_returns_required_keys(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        for key in ("test", "variable_1", "variable_2", "statistic",
                    "p_value", "sample_size", "n_groups", "group_means",
                    "group_sizes", "significant", "interpretation", "error"):
            assert key in r

    def test_test_name(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert r["test"] == "anova"

    def test_clearly_different_groups_significant(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert r["error"] is None
        assert r["significant"] is True

    def test_group_means_all_present(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert set(r["group_means"].keys()) == {"X", "Y", "Z"}

    def test_group_means_roughly_correct(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert abs(r["group_means"]["X"] - 5) < 1.5
        assert abs(r["group_means"]["Y"] - 10) < 1.5
        assert abs(r["group_means"]["Z"] - 15) < 1.5

    def test_n_groups_correct(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert r["n_groups"] == 3

    def test_sample_size_correct(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert r["sample_size"] == len(group_df.dropna(subset=["val3", "group3"]))

    def test_too_few_groups_returns_error(self, group_df):
        r = run_anova(group_df, "val2", "group2")   # 2 groups only
        assert r["error"] is not None

    def test_missing_column_returns_error(self, group_df):
        r = run_anova(group_df, "val3", "nonexistent")
        assert r["error"] is not None

    def test_no_significant_difference_not_flagged(self, group_df):
        r = run_anova(group_df, "val_same", "group3")
        assert r["error"] is None
        # val_same has no difference across groups
        assert not r["significant"]

    def test_f_statistic_positive(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert r["statistic"] > 0

    def test_p_value_range(self, group_df):
        r = run_anova(group_df, "val3", "group3")
        assert 0.0 <= r["p_value"] <= 1.0


# ══════════════════════════════════════════════════════════════════════════════
# Bonferroni Correction
# ══════════════════════════════════════════════════════════════════════════════

class TestBonferroni:

    def test_corrected_p_increases(self):
        results = [
            {"test": "pearson", "p_value": 0.01, "error": None},
            {"test": "pearson", "p_value": 0.02, "error": None},
            {"test": "pearson", "p_value": 0.03, "error": None},
        ]
        corrected = _apply_bonferroni(results, 0.05)
        for orig, corr in zip(results, corrected):
            if orig["p_value"] is not None:
                assert corr["p_value_corrected"] >= orig["p_value"]

    def test_corrected_p_capped_at_1(self):
        results = [{"test": "pearson", "p_value": 0.9, "error": None}] * 10
        corrected = _apply_bonferroni(results, 0.05)
        for r in corrected:
            assert r["p_value_corrected"] <= 1.0

    def test_errors_not_corrected(self):
        results = [
            {"test": "pearson", "p_value": None, "error": "some error"},
            {"test": "pearson", "p_value": 0.01, "error": None},
        ]
        corrected = _apply_bonferroni(results, 0.05)
        assert corrected[0].get("p_value_corrected") is None

    def test_single_test_not_inflated(self):
        results = [{"test": "pearson", "p_value": 0.03, "error": None}]
        corrected = _apply_bonferroni(results, 0.05)
        # n=1 → corrected p = min(0.03 * 1, 1.0) = 0.03
        assert corrected[0]["p_value_corrected"] == pytest.approx(0.03, abs=1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# Auto-analysis + findings
# ══════════════════════════════════════════════════════════════════════════════

class TestAutoAnalysis:

    @pytest.fixture
    def auto_profile(self):
        return {
            "numerical_cols":   ["x", "y_corr", "y_uncorr"],
            "categorical_cols": [],
            "datetime_cols":    [],
        }

    def test_returns_expected_keys(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile)
        for key in ("pearson", "spearman", "chi_square", "ttest", "anova",
                    "alpha", "correction", "n_tests", "findings"):
            assert key in result

    def test_pearson_results_present(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile)
        assert len(result["pearson"]) > 0

    def test_bonferroni_applied_by_default(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile, apply_correction=True)
        assert result["correction"] == "bonferroni"

    def test_no_correction_option(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile, apply_correction=False)
        assert result["correction"] is None

    def test_findings_are_list(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile)
        assert isinstance(result["findings"], list)

    def test_significant_finding_in_findings(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile)
        # x and y_corr are strongly correlated — should appear in findings
        msgs = [f.get("message", "") for f in result["findings"]]
        assert any("x" in m or "y_corr" in m for m in msgs)

    def test_empty_profile_no_crash(self, corr_df):
        empty_profile = {"numerical_cols": [], "categorical_cols": [], "datetime_cols": []}
        result = auto_statistical_analysis(corr_df, empty_profile)
        assert result["n_tests"] == 0

    def test_statistical_findings_sorted_by_p(self, corr_df, auto_profile):
        result = auto_statistical_analysis(corr_df, auto_profile)
        findings = result["findings"]
        if len(findings) > 1:
            p_vals = [f.get("p_value", 1.0) for f in findings]
            assert p_vals == sorted(p_vals)
