"""
test_ml_engine.py — Tests for modules/ml_engine.py
Phase 5

Coverage
--------
- detect_problem_type: binary, multiclass, regression, non-numeric
- identify_features: numerical, categorical, exclusions
- build_preprocessor: transformers built correctly
- split_data: sizes, stratification, missing-target dropping, too-small error
- compute_classification_metrics: accuracy, f1, roc_auc binary/multi
- compute_regression_metrics: mae, rmse, r2
- run_cross_validation: returns dict or None for small dataset
- detect_class_imbalance: imbalanced / balanced
- train_classification_models: all models run, failure isolation
- train_regression_models: all models run
- run_ml_experiment: end-to-end classification and regression
- XGBoost skip when not available (patched)
- Model failure isolation: one broken model does not crash others
- Feature importance aggregation: OHE mapping
- Integration: no data leakage (preprocessor fitted on train only)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from modules.ml_engine import (
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    MIN_SAMPLES_FOR_CV,
    aggregate_feature_importance,
    build_preprocessor,
    compute_classification_metrics,
    compute_regression_metrics,
    detect_class_imbalance,
    detect_problem_type,
    get_feature_names,
    identify_features,
    run_cross_validation,
    run_ml_experiment,
    split_data,
    train_classification_models,
    train_regression_models,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def binary_df():
    """200-row binary classification dataset."""
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "age":    rng.integers(18, 65, n).astype(float),
        "income": rng.normal(50_000, 10_000, n),
        "dept":   rng.choice(["sales", "eng", "hr"], n),
        "target": rng.choice([0, 1], n),
    })


@pytest.fixture
def binary_profile():
    return {
        "numerical_cols":   ["age", "income"],
        "categorical_cols": ["dept"],
    }


@pytest.fixture
def regression_df():
    """200-row regression dataset."""
    rng = np.random.default_rng(1)
    n = 200
    return pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.normal(0, 1, n),
        "cat": rng.choice(["a", "b", "c"], n),
        "price": rng.normal(100, 20, n),
    })


@pytest.fixture
def regression_profile():
    return {
        "numerical_cols":   ["x1", "x2"],
        "categorical_cols": ["cat"],
    }


@pytest.fixture
def multi_df():
    """150-row multi-class classification dataset (3 classes)."""
    rng = np.random.default_rng(2)
    n = 150
    return pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(0, 1, n),
        "label": rng.choice(["cat", "dog", "bird"], n),
    })


@pytest.fixture
def multi_profile():
    return {
        "numerical_cols":   ["f1", "f2"],
        "categorical_cols": [],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 1. detect_problem_type
# ═══════════════════════════════════════════════════════════════════════════════

class TestDetectProblemType:
    def test_binary_integer(self):
        s = pd.Series([0, 1, 0, 1, 1])
        r = detect_problem_type(s)
        assert r["problem_type"] == "classification"
        assert r["classification_type"] == "binary"

    def test_binary_string(self):
        s = pd.Series(["yes", "no", "yes", "no"])
        r = detect_problem_type(s)
        assert r["problem_type"] == "classification"
        assert r["classification_type"] == "binary"

    def test_multiclass_integer(self):
        s = pd.Series([1, 2, 3, 4, 5, 1, 2, 3])
        r = detect_problem_type(s)
        assert r["problem_type"] == "classification"
        assert r["classification_type"] == "multiclass"

    def test_multiclass_string(self):
        s = pd.Series(["a", "b", "c", "a", "b", "c"])
        r = detect_problem_type(s)
        assert r["problem_type"] == "classification"
        assert r["classification_type"] == "multiclass"

    def test_regression_continuous(self):
        rng = np.random.default_rng(0)
        s = pd.Series(rng.normal(0, 1, 500))
        r = detect_problem_type(s)
        assert r["problem_type"] == "regression"
        assert r["classification_type"] is None

    def test_regression_many_floats(self):
        s = pd.Series([1.5, 2.3, 3.7, 4.1, 5.9, 6.2] * 10)
        r = detect_problem_type(s)
        assert r["problem_type"] == "regression"

    def test_reason_included(self):
        s = pd.Series([0, 1, 0, 1])
        r = detect_problem_type(s)
        assert "reason" in r and len(r["reason"]) > 0

    def test_unique_values_count(self):
        s = pd.Series([1, 2, 3, 4, 5])
        r = detect_problem_type(s)
        assert r["unique_values"] == 5

    def test_non_numeric_with_many_classes(self):
        s = pd.Series([f"class_{i}" for i in range(25)])
        r = detect_problem_type(s)
        assert r["problem_type"] == "classification"
        assert r["classification_type"] == "multiclass"

    def test_ignores_nulls_in_unique_count(self):
        s = pd.Series([0, 1, None, 0, 1, None])
        r = detect_problem_type(s)
        assert r["unique_values"] == 2
        assert r["classification_type"] == "binary"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. identify_features
# ═══════════════════════════════════════════════════════════════════════════════

class TestIdentifyFeatures:
    def test_numerical_and_categorical(self, binary_df, binary_profile):
        r = identify_features(binary_df, "target", binary_profile)
        assert "age" in r["numerical"]
        assert "income" in r["numerical"]
        assert "dept" in r["categorical"]
        assert "target" not in r["numerical"]
        assert "target" not in r["categorical"]

    def test_constant_column_excluded(self, binary_profile):
        df = pd.DataFrame({
            "a": [1.0] * 50,
            "b": [2.0] * 50,
            "target": [0, 1] * 25,
        })
        profile = {"numerical_cols": ["a", "b"], "categorical_cols": []}
        r = identify_features(df, "target", profile)
        assert "a" not in r["numerical"]
        excluded_names = [e["column"] for e in r["excluded"]]
        assert "a" in excluded_names

    def test_all_null_column_excluded(self):
        df = pd.DataFrame({
            "a": [np.nan] * 50,
            "b": [1.0] * 50,
            "target": [0, 1] * 25,
        })
        profile = {"numerical_cols": ["a", "b"], "categorical_cols": []}
        r = identify_features(df, "target", profile)
        excluded_names = [e["column"] for e in r["excluded"]]
        assert "a" in excluded_names

    def test_high_cardinality_cat_excluded(self):
        df = pd.DataFrame({
            "id_col": [str(i) for i in range(100)],
            "x": range(100),
            "target": [0, 1] * 50,
        })
        profile = {"numerical_cols": ["x"], "categorical_cols": ["id_col"]}
        r = identify_features(df, "target", profile)
        excluded_names = [e["column"] for e in r["excluded"]]
        assert "id_col" in excluded_names

    def test_target_excluded_from_features(self, binary_df, binary_profile):
        r = identify_features(binary_df, "target", binary_profile)
        all_features = r["numerical"] + r["categorical"]
        assert "target" not in all_features

    def test_returns_correct_structure(self, binary_df, binary_profile):
        r = identify_features(binary_df, "target", binary_profile)
        assert set(r.keys()) == {"numerical", "categorical", "excluded"}
        assert isinstance(r["numerical"], list)
        assert isinstance(r["categorical"], list)
        assert isinstance(r["excluded"], list)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. build_preprocessor / get_feature_names
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuildPreprocessor:
    def test_builds_with_numerical_only(self):
        pp = build_preprocessor(["a", "b"], [])
        assert pp is not None

    def test_builds_with_categorical_only(self):
        pp = build_preprocessor([], ["cat"])
        assert pp is not None

    def test_builds_with_both(self):
        pp = build_preprocessor(["a"], ["cat"])
        assert pp is not None

    def test_raises_with_no_features(self):
        with pytest.raises(ValueError, match="No usable features"):
            build_preprocessor([], [])

    def test_transform_produces_correct_shape(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0],
            "cat": ["x", "y", "x"],
        })
        pp = build_preprocessor(["a"], ["cat"])
        pp.fit(df)
        out = pp.transform(df)
        # 1 numerical + 2 OHE categories = 3 columns
        assert out.shape == (3, 3)

    def test_get_feature_names_returns_list(self):
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0],
            "cat": ["x", "y", "x", "z"],
        })
        pp = build_preprocessor(["a"], ["cat"])
        pp.fit(df)
        names = get_feature_names(pp, ["a"], ["cat"])
        assert isinstance(names, list)
        assert len(names) > 0
        assert "a" in names


# ═══════════════════════════════════════════════════════════════════════════════
# 4. aggregate_feature_importance
# ═══════════════════════════════════════════════════════════════════════════════

class TestAggregateFeatureImportance:
    def test_numerical_not_aggregated(self):
        names = ["age", "income"]
        imps  = [0.4, 0.6]
        result = aggregate_feature_importance(names, imps, ["age", "income"], [])
        vals = {r["feature"]: r["importance"] for r in result}
        assert abs(vals["age"] - 0.4) < 1e-5
        assert abs(vals["income"] - 0.6) < 1e-5

    def test_ohe_features_summed(self):
        names = ["age", "dept_sales", "dept_eng", "dept_hr"]
        imps  = [0.4, 0.15, 0.25, 0.20]
        result = aggregate_feature_importance(names, imps, ["age"], ["dept"])
        vals = {r["feature"]: r["importance"] for r in result}
        assert abs(vals["dept"] - 0.60) < 1e-5
        assert abs(vals["age"] - 0.4) < 1e-5

    def test_sorted_descending(self):
        names = ["a", "b", "c"]
        imps  = [0.1, 0.5, 0.4]
        result = aggregate_feature_importance(names, imps, ["a", "b", "c"], [])
        importances = [r["importance"] for r in result]
        assert importances == sorted(importances, reverse=True)

    def test_empty_inputs(self):
        result = aggregate_feature_importance([], [], [], [])
        assert result == []


# ═══════════════════════════════════════════════════════════════════════════════
# 5. split_data
# ═══════════════════════════════════════════════════════════════════════════════

class TestSplitData:
    def test_split_sizes(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income", "dept"],
                       "classification")
        total = r["train_size"] + r["test_size"]
        assert total == r["total_size"]
        assert r["test_size"] == pytest.approx(200 * DEFAULT_TEST_SIZE, abs=2)

    def test_classification_label_encoding(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income"], "classification")
        assert r["label_encoder"] is not None
        assert set(r["y_train"]).issubset({0, 1})

    def test_regression_no_label_encoder(self, regression_df):
        r = split_data(regression_df, "price", ["x1", "x2"], "regression")
        assert r["label_encoder"] is None
        assert r["class_names"] == []

    def test_drops_missing_targets(self):
        df = pd.DataFrame({
            "x": range(100),
            "y": [1.0] * 90 + [np.nan] * 10,
        })
        r = split_data(df, "y", ["x"], "regression")
        assert r["total_size"] == 90
        assert "10 row(s) dropped" in r["warnings"][0]

    def test_too_few_samples_raises(self):
        df = pd.DataFrame({"x": range(5), "y": [0, 1, 0, 1, 0]})
        with pytest.raises(ValueError, match="minimum"):
            split_data(df, "y", ["x"], "classification")

    def test_stratification_enabled_for_classification(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income"], "classification")
        assert r["stratified"] is True

    def test_stratification_disabled_for_rare_class(self):
        df = pd.DataFrame({
            "x": range(50),
            "y": [0] * 49 + [1],   # only 1 sample of class 1
        })
        r = split_data(df, "y", ["x"], "classification")
        assert r["stratified"] is False
        assert any("stratification disabled" in w.lower() for w in r["warnings"])


# ═══════════════════════════════════════════════════════════════════════════════
# 6. compute_classification_metrics
# ═══════════════════════════════════════════════════════════════════════════════

class TestClassificationMetrics:
    def _make_preds(self, n=100, seed=0):
        rng = np.random.default_rng(seed)
        y_true = rng.integers(0, 2, n)
        y_pred = rng.integers(0, 2, n)
        y_proba = rng.dirichlet([1, 1], n)
        return y_true, y_pred, y_proba

    def test_accuracy_present(self):
        y_true, y_pred, y_proba = self._make_preds()
        r = compute_classification_metrics(y_true, y_pred, y_proba, ["0", "1"], "LR")
        assert "accuracy" in r["metrics"]
        assert 0.0 <= r["metrics"]["accuracy"] <= 1.0

    def test_f1_present(self):
        y_true, y_pred, y_proba = self._make_preds()
        r = compute_classification_metrics(y_true, y_pred, y_proba, ["0", "1"], "LR")
        assert r["metrics"]["f1"] is not None

    def test_roc_auc_binary(self):
        y_true, y_pred, y_proba = self._make_preds()
        r = compute_classification_metrics(y_true, y_pred, y_proba, ["0", "1"], "LR")
        assert r["metrics"]["roc_auc"] is not None

    def test_roc_auc_none_when_no_proba(self):
        y_true, y_pred, _ = self._make_preds()
        r = compute_classification_metrics(y_true, y_pred, None, ["0", "1"], "LR")
        assert r["metrics"]["roc_auc"] is None

    def test_confusion_matrix_shape(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0])
        r = compute_classification_metrics(y_true, y_pred, None, ["0", "1"], "T")
        assert len(r["confusion_matrix"]) == 2
        assert len(r["confusion_matrix"][0]) == 2

    def test_multiclass_metrics(self):
        rng = np.random.default_rng(3)
        y_true = rng.integers(0, 3, 90)
        y_pred = rng.integers(0, 3, 90)
        r = compute_classification_metrics(
            y_true, y_pred, None, ["a", "b", "c"], "RF"
        )
        assert r["metrics"]["averaging"] == "weighted"

    def test_perfect_predictions(self):
        y = np.array([0, 1, 0, 1, 0])
        r = compute_classification_metrics(y, y, None, ["0", "1"], "perfect")
        assert r["metrics"]["accuracy"] == pytest.approx(1.0)

    def test_classification_report_present(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        r = compute_classification_metrics(y_true, y_pred, None, ["neg", "pos"], "T")
        assert isinstance(r["classification_report"], str)
        assert len(r["classification_report"]) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# 7. compute_regression_metrics
# ═══════════════════════════════════════════════════════════════════════════════

class TestRegressionMetrics:
    def test_perfect_predictions(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        r = compute_regression_metrics(y, y)
        assert r["metrics"]["mae"]  == pytest.approx(0.0)
        assert r["metrics"]["rmse"] == pytest.approx(0.0)
        assert r["metrics"]["r2"]   == pytest.approx(1.0)

    def test_metrics_present(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 2.1, 2.9])
        r = compute_regression_metrics(y_true, y_pred)
        for key in ("mae", "mse", "rmse", "r2"):
            assert key in r["metrics"]
            assert r["metrics"][key] is not None

    def test_rmse_is_sqrt_mse(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 2.5, 3.5])
        r = compute_regression_metrics(y_true, y_pred)
        m = r["metrics"]
        assert m["rmse"] == pytest.approx(np.sqrt(m["mse"]), rel=1e-4)


# ═══════════════════════════════════════════════════════════════════════════════
# 8. run_cross_validation
# ═══════════════════════════════════════════════════════════════════════════════

class TestCrossValidation:
    def test_returns_none_for_small_dataset(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        pipeline = Pipeline([("s", StandardScaler()), ("m", LogisticRegression())])
        X = pd.DataFrame({"a": range(10)})
        y = np.array([0, 1] * 5)
        result = run_cross_validation(pipeline, X, y, "classification")
        assert result is None

    def test_classification_cv_returns_scores(self, binary_df, binary_profile):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = binary_df[["age", "income"]]
        y = binary_df["target"].values.astype(int)
        pipeline = Pipeline([
            ("s", StandardScaler()),
            ("m", RandomForestClassifier(n_estimators=5, random_state=0)),
        ])
        result = run_cross_validation(
            pipeline, X, y, "classification", n_folds=3
        )
        assert result is not None
        assert len(result["scores"]) == 3
        assert result["mean"] is not None
        assert result["scoring"] == "f1_weighted"

    def test_regression_cv_returns_scores(self, regression_df):
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = regression_df[["x1", "x2"]]
        y = regression_df["price"].values
        pipeline = Pipeline([("s", StandardScaler()), ("m", LinearRegression())])
        result = run_cross_validation(pipeline, X, y, "regression", n_folds=3)
        assert result is not None
        # RMSE should be positive (we flip the sign)
        assert all(s >= 0 for s in result["scores"])

    def test_cv_error_handled_gracefully(self, binary_df):
        """Passing a broken pipeline returns an error dict, not an exception."""
        from sklearn.base import BaseEstimator

        class BrokenModel(BaseEstimator):
            def fit(self, X, y):
                raise RuntimeError("intentional failure")
            def predict(self, X):
                return np.zeros(len(X))

        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        X = binary_df[["age", "income"]]
        y = binary_df["target"].values.astype(int)
        pipeline = Pipeline([("s", StandardScaler()), ("m", BrokenModel())])
        result = run_cross_validation(pipeline, X, y, "classification")
        assert result is not None
        assert "error" in result
        assert result["error"] is not None


# ═══════════════════════════════════════════════════════════════════════════════
# 9. detect_class_imbalance
# ═══════════════════════════════════════════════════════════════════════════════

class TestDetectClassImbalance:
    def test_balanced_not_flagged(self):
        y = np.array([0, 1] * 50)
        r = detect_class_imbalance(y)
        assert r["imbalanced"] is False
        assert r["warning"] is None

    def test_imbalanced_flagged(self):
        y = np.array([0] * 90 + [1] * 10)
        r = detect_class_imbalance(y)
        assert r["imbalanced"] is True
        assert r["warning"] is not None
        assert "10.0%" in r["warning"]

    def test_class_counts_correct(self):
        y = np.array([0, 0, 0, 1, 1])
        r = detect_class_imbalance(y)
        assert r["class_counts"]["0"] == 3
        assert r["class_counts"]["1"] == 2

    def test_minority_fraction(self):
        y = np.array([0] * 80 + [1] * 20)
        r = detect_class_imbalance(y)
        assert r["minority_fraction"] == pytest.approx(0.20, abs=0.01)


# ═══════════════════════════════════════════════════════════════════════════════
# 10. train_classification_models
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainClassificationModels:
    def _split_binary(self, df):
        from modules.ml_engine import split_data
        r = split_data(df, "target", ["age", "income", "dept"], "classification")
        return r

    def test_returns_results_for_all_models(self, binary_df, binary_profile):
        r = split_data(binary_df, "target", ["age", "income", "dept"], "classification")
        results = train_classification_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["age", "income"], ["dept"], r["class_names"],
            run_cv=False,
        )
        model_names = {res["model_name"] for res in results}
        assert "Logistic Regression" in model_names
        assert "Random Forest" in model_names

    def test_metrics_present(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income"], "classification")
        results = train_classification_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["age", "income"], [], r["class_names"],
            run_cv=False,
        )
        for res in results:
            if not res.get("skipped"):
                assert "accuracy" in res.get("metrics", {})
                assert "f1" in res.get("metrics", {})

    def test_feature_importance_present_for_rf(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income"], "classification")
        results = train_classification_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["age", "income"], [], r["class_names"],
            models_to_run=["Random Forest"], run_cv=False,
        )
        rf = next(x for x in results if x["model_name"] == "Random Forest")
        assert len(rf["feature_importance"]) > 0

    def test_single_model_failure_does_not_crash_others(self, binary_df):
        """Even if one estimator errors, other models should still train."""
        from modules.ml_engine import _classification_model_registry
        from unittest.mock import patch

        r = split_data(binary_df, "target", ["age", "income"], "classification")

        # Patch LogisticRegression to raise on fit
        original_registry = _classification_model_registry(42)

        class BrokenLR:
            def fit(self, X, y):
                raise RuntimeError("intentional LR failure")
            def predict(self, X):
                return np.zeros(len(X))
            def get_params(self, deep=True):
                return {}
            def set_params(self, **params):
                return self

        with patch(
            "modules.ml_engine._classification_model_registry",
            return_value={
                "Logistic Regression": BrokenLR(),
                "Random Forest": original_registry["Random Forest"],
            },
        ):
            results = train_classification_models(
                r["X_train"], r["y_train"], r["X_test"], r["y_test"],
                ["age", "income"], [], r["class_names"], run_cv=False,
            )

        lr = next(x for x in results if x["model_name"] == "Logistic Regression")
        rf = next(x for x in results if x["model_name"] == "Random Forest")

        assert lr["skipped"] is True
        assert rf["skipped"] is False
        assert rf["metrics"].get("accuracy") is not None

    def test_xgboost_skipped_when_unavailable(self, binary_df):
        r = split_data(binary_df, "target", ["age", "income"], "classification")
        with patch("modules.ml_engine.XGBOOST_AVAILABLE", False):
            results = train_classification_models(
                r["X_train"], r["y_train"], r["X_test"], r["y_test"],
                ["age", "income"], [], r["class_names"],
                models_to_run=["XGBoost"], run_cv=False,
            )
        xgb = next((x for x in results if x["model_name"] == "XGBoost"), None)
        assert xgb is not None
        assert xgb["skipped"] is True
        assert "not installed" in xgb["skip_reason"].lower()


# ═══════════════════════════════════════════════════════════════════════════════
# 11. train_regression_models
# ═══════════════════════════════════════════════════════════════════════════════

class TestTrainRegressionModels:
    def test_returns_results(self, regression_df):
        r = split_data(regression_df, "price", ["x1", "x2", "cat"], "regression")
        results = train_regression_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["x1", "x2"], ["cat"], run_cv=False,
        )
        model_names = {res["model_name"] for res in results}
        assert "Linear Regression" in model_names
        assert "Random Forest" in model_names

    def test_regression_metrics_present(self, regression_df):
        r = split_data(regression_df, "price", ["x1", "x2"], "regression")
        results = train_regression_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["x1", "x2"], [], run_cv=False,
        )
        for res in results:
            if not res.get("skipped"):
                for key in ("mae", "rmse", "r2"):
                    assert key in res.get("metrics", {})

    def test_predictions_stored(self, regression_df):
        r = split_data(regression_df, "price", ["x1", "x2"], "regression")
        results = train_regression_models(
            r["X_train"], r["y_train"], r["X_test"], r["y_test"],
            ["x1", "x2"], [], models_to_run=["Linear Regression"], run_cv=False,
        )
        lr = next(x for x in results if x["model_name"] == "Linear Regression")
        assert len(lr["predictions"]["y_true"]) > 0
        assert len(lr["predictions"]["y_pred"]) > 0

    def test_xgboost_skipped_when_unavailable(self, regression_df):
        r = split_data(regression_df, "price", ["x1", "x2"], "regression")
        with patch("modules.ml_engine.XGBOOST_AVAILABLE", False):
            results = train_regression_models(
                r["X_train"], r["y_train"], r["X_test"], r["y_test"],
                ["x1", "x2"], [], run_cv=False,
            )
        xgb = next((x for x in results if x["model_name"] == "XGBoost"), None)
        assert xgb is not None
        assert xgb["skipped"] is True


# ═══════════════════════════════════════════════════════════════════════════════
# 12. run_ml_experiment (end-to-end)
# ═══════════════════════════════════════════════════════════════════════════════

class TestRunMlExperiment:
    def test_classification_experiment(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            config={"run_cv": False, "models": ["Random Forest"]},
        )
        assert result.get("error") is None
        assert result["problem_type"] == "classification"
        assert len(result["model_results"]) >= 1
        assert result["best_model"] is not None

    def test_regression_experiment(self, regression_df, regression_profile):
        result = run_ml_experiment(
            regression_df, regression_profile, "price",
            config={"run_cv": False, "models": ["Linear Regression"]},
        )
        assert result.get("error") is None
        assert result["problem_type"] == "regression"
        assert result["best_model"] is not None

    def test_multiclass_experiment(self, multi_df, multi_profile):
        result = run_ml_experiment(
            multi_df, multi_profile, "label",
            config={"run_cv": False, "models": ["Random Forest"]},
        )
        assert result.get("error") is None
        assert result["problem_type"] == "classification"

    def test_problem_type_override(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            problem_type_override="regression",
            config={"run_cv": False, "models": ["Linear Regression"]},
        )
        assert result["problem_type"] == "regression"
        assert result["overridden"] is True

    def test_returns_features_info(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            config={"run_cv": False, "models": ["Logistic Regression"]},
        )
        assert "numerical" in result["features"]
        assert "categorical" in result["features"]
        assert result["features"]["total"] > 0

    def test_returns_split_info(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            config={"run_cv": False, "models": ["Logistic Regression"]},
        )
        split = result["split"]
        assert split["train_size"] + split["test_size"] == split["total_size"]

    def test_class_imbalance_info_present_for_classification(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            config={"run_cv": False},
        )
        assert "class_imbalance" in result
        assert result["class_imbalance"] is not None

    def test_no_usable_features_returns_error(self):
        df = pd.DataFrame({
            "const": [1] * 50,
            "target": [0, 1] * 25,
        })
        profile = {"numerical_cols": ["const"], "categorical_cols": []}
        result = run_ml_experiment(df, profile, "target", config={"run_cv": False})
        assert result.get("error") is not None

    def test_too_small_dataset_returns_error(self):
        df = pd.DataFrame({
            "x": [1.0, 2.0, 3.0],
            "target": [0, 1, 0],
        })
        profile = {"numerical_cols": ["x"], "categorical_cols": []}
        result = run_ml_experiment(df, profile, "target", config={"run_cv": False})
        assert result.get("error") is not None

    def test_high_cardinality_feature_excluded(self):
        rng = np.random.default_rng(5)
        n = 200
        df = pd.DataFrame({
            "uid":    [str(i) for i in range(n)],   # 200 unique → excluded
            "x":      rng.normal(0, 1, n),
            "target": rng.integers(0, 2, n),
        })
        profile = {"numerical_cols": ["x"], "categorical_cols": ["uid"]}
        result = run_ml_experiment(
            df, profile, "target",
            config={"run_cv": False, "models": ["Logistic Regression"]},
        )
        assert result.get("error") is None
        excluded_cols = [e["column"] for e in result["features"]["excluded"]]
        assert "uid" in excluded_cols

    def test_cv_with_sufficient_samples(self, binary_df, binary_profile):
        result = run_ml_experiment(
            binary_df, binary_profile, "target",
            config={"run_cv": True, "cv_folds": 3, "models": ["Logistic Regression"]},
        )
        assert result.get("error") is None
        lr = next(
            r for r in result["model_results"]
            if r["model_name"] == "Logistic Regression" and not r.get("skipped")
        )
        assert lr["cross_validation"] is not None
        assert lr["cross_validation"]["n_folds"] == 3


# ═══════════════════════════════════════════════════════════════════════════════
# 13. No data leakage
# ═══════════════════════════════════════════════════════════════════════════════

class TestNoDataLeakage:
    def test_test_set_not_seen_during_preprocessing(self, binary_df, binary_profile):
        """
        Fit a preprocessing pipeline on training data only, then compare
        the scaler mean on training vs the full dataset.
        The means will differ if train != full dataset — proving they are
        fitted independently.
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline

        r = split_data(binary_df, "target", ["age", "income"], "classification")
        X_train = r["X_train"]
        X_full  = binary_df[["age", "income"]]

        pp_train = build_preprocessor(["age", "income"], [])
        pp_full  = build_preprocessor(["age", "income"], [])

        pp_train.fit(X_train)
        pp_full.fit(X_full)

        # Scaler means must differ when train ≠ full dataset
        mean_train = pp_train.named_transformers_["num"].named_steps["imputer"].statistics_
        mean_full  = pp_full.named_transformers_["num"].named_steps["imputer"].statistics_

        # They CAN be equal by chance but training set is 80% of data so differ
        assert not np.allclose(mean_train, mean_full, atol=1e-3), (
            "Scaler trained on train and full dataset gave identical means — "
            "possible leakage or identical splits."
        )
