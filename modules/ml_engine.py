"""
ml_engine.py — Machine Learning Engine

Handles problem-type detection, feature identification, preprocessing,
train/test split, model training, evaluation, and cross-validation.

All results are structured dicts compatible with the Evidence Layer.
No GenAI or LLM calls are made here.

Data-leakage guarantee
----------------------
Preprocessing (imputation, scaling, encoding) is fitted ONLY on X_train
inside a scikit-learn Pipeline.  The test set never influences any
learned transformation.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score,
    classification_report as sk_classification_report,
)
from sklearn.model_selection import (
    KFold, StratifiedKFold,
    cross_val_score, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Optional XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_TEST_SIZE     = 0.20
DEFAULT_RANDOM_STATE  = 42
DEFAULT_CV_FOLDS      = 5
MIN_SAMPLES_FOR_SPLIT = 20
MIN_SAMPLES_FOR_CV    = 50
MIN_CLASS_SAMPLES     = 2      # minimum per class for stratified split
CLASSIFICATION_UNIQUE_THRESHOLD = 20   # numeric columns with ≤ this many uniques
IMBALANCE_THRESHOLD   = 0.15   # minority-class fraction below this → warn
MAX_OHE_CATEGORIES    = 50     # categorical columns with more unique vals → excluded


# ══════════════════════════════════════════════════════════════════════════════
# 1. Problem-type detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_problem_type(series: pd.Series) -> dict:
    """
    Infer whether a target column represents classification or regression.

    Returns
    -------
    {
        "problem_type":        "classification" | "regression",
        "classification_type": "binary" | "multiclass" | None,
        "target_dtype":        str,
        "unique_values":       int,
        "reason":              str,
    }
    """
    clean = series.dropna()
    n_unique = int(clean.nunique())
    dtype_str = str(series.dtype)
    is_numeric = pd.api.types.is_numeric_dtype(series)

    # Non-numeric → always classification
    if not is_numeric:
        ctype = "binary" if n_unique == 2 else "multiclass"
        return {
            "problem_type": "classification",
            "classification_type": ctype,
            "target_dtype": dtype_str,
            "unique_values": n_unique,
            "reason": f"Non-numeric dtype '{dtype_str}' → classification ({ctype}).",
        }

    # Boolean or binary integer
    if n_unique <= 2:
        return {
            "problem_type": "classification",
            "classification_type": "binary",
            "target_dtype": dtype_str,
            "unique_values": n_unique,
            "reason": f"Only {n_unique} unique value(s) → binary classification.",
        }

    # Numeric with few unique values → likely ordinal/class labels
    if n_unique <= CLASSIFICATION_UNIQUE_THRESHOLD:
        # Additional check: are all values integers?
        all_int = bool((clean == clean.round()).all())
        if all_int:
            ctype = "multiclass"
            return {
                "problem_type": "classification",
                "classification_type": ctype,
                "target_dtype": dtype_str,
                "unique_values": n_unique,
                "reason": (
                    f"Numeric with {n_unique} unique integer value(s) "
                    f"(≤ {CLASSIFICATION_UNIQUE_THRESHOLD}) → multiclass classification."
                ),
            }

    # Otherwise treat as regression
    return {
        "problem_type": "regression",
        "classification_type": None,
        "target_dtype": dtype_str,
        "unique_values": n_unique,
        "reason": (
            f"Continuous numeric target with {n_unique} unique values → regression."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. Feature identification
# ══════════════════════════════════════════════════════════════════════════════

def identify_features(
    df: pd.DataFrame,
    target_col: str,
    profile: dict,
) -> dict:
    """
    Separate columns into usable numerical / categorical features and
    excluded columns.

    Returns
    -------
    {
        "numerical":  [str, ...],
        "categorical":[str, ...],
        "excluded":   [{"column": str, "reason": str}, ...],
    }
    """
    num_from_profile  = set(profile.get("numerical_cols",  []))
    cat_from_profile  = set(profile.get("categorical_cols", []))
    all_cols          = [c for c in df.columns if c != target_col]

    numerical:   list[str]  = []
    categorical: list[str]  = []
    excluded:    list[dict] = []

    for col in all_cols:
        series = df[col]

        # Completely empty
        if series.isnull().all():
            excluded.append({"column": col, "reason": "All values are missing."})
            continue

        # Constant
        if series.nunique(dropna=True) <= 1:
            excluded.append({"column": col, "reason": "Constant column — no predictive value."})
            continue

        if col in num_from_profile:
            numerical.append(col)
        elif col in cat_from_profile:
            n_unique = series.nunique(dropna=True)
            if n_unique > MAX_OHE_CATEGORIES:
                excluded.append({
                    "column": col,
                    "reason": (
                        f"High-cardinality categorical ({n_unique} unique values > "
                        f"{MAX_OHE_CATEGORIES}). Excluded to avoid feature explosion."
                    ),
                })
            else:
                categorical.append(col)
        else:
            # Fallback: try to use numeric dtype as numerical
            if pd.api.types.is_numeric_dtype(series):
                numerical.append(col)
            else:
                n_unique = series.nunique(dropna=True)
                if n_unique <= MAX_OHE_CATEGORIES:
                    categorical.append(col)
                else:
                    excluded.append({
                        "column": col,
                        "reason": f"Unclassified with {n_unique} unique values — excluded.",
                    })

    return {"numerical": numerical, "categorical": categorical, "excluded": excluded}


# ══════════════════════════════════════════════════════════════════════════════
# 3. Preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def build_preprocessor(
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
    - Imputes numerical with median, then scales.
    - Imputes categorical with 'missing', then one-hot encodes.

    Fitted ONLY on training data inside a Pipeline — never on full dataset.
    """
    transformers = []

    if numerical_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ])
        transformers.append(("num", num_pipe, numerical_cols))

    if categorical_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )),
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No usable features to build a preprocessor.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_feature_names(
    preprocessor: ColumnTransformer,
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Return clean feature names from a fitted ColumnTransformer."""
    names: list[str] = []
    for tr_name, transformer, cols in preprocessor.transformers_:
        if tr_name == "remainder":
            continue
        try:
            encoded = transformer.get_feature_names_out(cols)
        except Exception:
            encoded = list(cols)
        names.extend(encoded)
    return [str(n) for n in names]


def aggregate_feature_importance(
    feature_names: list[str],
    importances: list[float],
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> list[dict]:
    """
    Sum one-hot-encoded feature importances back to the original column.

    Returns list sorted by descending importance.
    """
    agg: dict[str, float] = {}
    for name, imp in zip(feature_names, importances):
        original = _map_to_original(name, numerical_cols, categorical_cols)
        agg[original] = agg.get(original, 0.0) + float(imp)

    result = [
        {"feature": k, "importance": round(v, 6)}
        for k, v in sorted(agg.items(), key=lambda x: x[1], reverse=True)
    ]
    return result


def _map_to_original(
    encoded_name: str,
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> str:
    """Map an encoded feature name back to its original column."""
    # Check numerical first (exact match)
    if encoded_name in numerical_cols:
        return encoded_name
    # Check categorical: OHE produces "colname_value"
    for col in sorted(categorical_cols, key=len, reverse=True):  # longest first
        if encoded_name.startswith(col + "_") or encoded_name == col:
            return col
    return encoded_name


# ══════════════════════════════════════════════════════════════════════════════
# 4. Train/test split
# ══════════════════════════════════════════════════════════════════════════════

def split_data(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    problem_type: str,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict:
    """
    Split into train/test sets.

    Uses stratification for classification when possible.
    Returns a dict with X_train, X_test, y_train, y_test, and metadata.
    """
    warnings_list: list[str] = []

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Drop rows where target is null
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask]
    n_dropped = (~valid_mask).sum()
    if n_dropped:
        warnings_list.append(f"{n_dropped} row(s) dropped due to missing target values.")

    n = len(X)
    if n < MIN_SAMPLES_FOR_SPLIT:
        raise ValueError(
            f"Only {n} usable samples after dropping missing targets "
            f"(minimum {MIN_SAMPLES_FOR_SPLIT})."
        )

    stratify = None
    if problem_type == "classification":
        # Only stratify if every class has >= MIN_CLASS_SAMPLES
        vc = y.value_counts()
        if (vc < MIN_CLASS_SAMPLES).any():
            warnings_list.append(
                "Some classes have fewer than 2 samples — stratification disabled."
            )
        else:
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    # Encode target for classification
    le = None
    class_names: list[str] = []
    if problem_type == "classification":
        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_test_enc  = le.transform(y_test)
        class_names = [str(c) for c in le.classes_]
    else:
        y_train_enc = y_train.values.astype(float)
        y_test_enc  = y_test.values.astype(float)

    return {
        "X_train":     X_train,
        "X_test":      X_test,
        "y_train":     y_train_enc,
        "y_test":      y_test_enc,
        "label_encoder": le,
        "class_names": class_names,
        "train_size":  int(len(X_train)),
        "test_size":   int(len(X_test)),
        "total_size":  int(n),
        "stratified":  stratify is not None,
        "warnings":    warnings_list,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. Metrics
# ══════════════════════════════════════════════════════════════════════════════

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
    model_name: str,
) -> dict:
    """Compute all classification metrics, returning None for unavailable ones."""
    is_binary = len(class_names) == 2
    avg = "binary" if is_binary else "weighted"

    metrics: dict[str, Any] = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": _safe_metric(precision_score, y_true, y_pred,
                                  average=avg, zero_division=0),
        "recall":    _safe_metric(recall_score,    y_true, y_pred,
                                  average=avg, zero_division=0),
        "f1":        _safe_metric(f1_score,        y_true, y_pred,
                                  average=avg, zero_division=0),
        "roc_auc":   None,
        "averaging": avg,
    }

    if y_proba is not None:
        try:
            if is_binary:
                metrics["roc_auc"] = round(
                    float(roc_auc_score(y_true, y_proba[:, 1])), 6
                )
            else:
                metrics["roc_auc"] = round(
                    float(roc_auc_score(
                        y_true, y_proba,
                        multi_class="ovr", average="weighted"
                    )), 6
                )
        except Exception as e:
            metrics["roc_auc"] = None
            metrics["roc_auc_error"] = str(e)

    cm = confusion_matrix(y_true, y_pred).tolist()
    report = sk_classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    )

    return {"metrics": metrics, "confusion_matrix": cm,
            "classification_report": report}


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Compute all regression metrics."""
    mae  = float(mean_absolute_error(y_true, y_pred))
    mse  = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2   = float(r2_score(y_true, y_pred))

    return {
        "metrics": {
            "mae":  round(mae,  6),
            "mse":  round(mse,  6),
            "rmse": round(rmse, 6),
            "r2":   round(r2,   6),
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. Cross-validation
# ══════════════════════════════════════════════════════════════════════════════

def run_cross_validation(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    problem_type: str,
    n_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict | None:
    """
    Run stratified (classification) or regular (regression) K-Fold CV.

    Returns None if the dataset is too small.
    """
    if len(X) < MIN_SAMPLES_FOR_CV:
        return None

    if problem_type == "classification":
        cv   = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        scoring = "f1_weighted"
    else:
        cv   = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        scoring = "neg_root_mean_squared_error"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=1)
    except Exception as e:
        return {"error": str(e), "scores": [], "mean": None, "std": None,
                "scoring": scoring, "n_folds": n_folds}

    if scoring == "neg_root_mean_squared_error":
        scores = -scores   # flip sign so higher = better

    return {
        "scores":  [round(float(s), 6) for s in scores],
        "mean":    round(float(scores.mean()), 6),
        "std":     round(float(scores.std()),  6),
        "scoring": scoring,
        "n_folds": n_folds,
        "error":   None,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. Class imbalance detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_class_imbalance(y: np.ndarray) -> dict:
    """
    Detect class imbalance in a classification target.

    Returns
    -------
    {
        "imbalanced": bool,
        "minority_class": str,
        "minority_fraction": float,
        "class_counts": {class: count},
        "warning": str | None,
    }
    """
    unique, counts = np.unique(y, return_counts=True)
    total = int(counts.sum())
    class_counts = {str(u): int(c) for u, c in zip(unique, counts)}
    min_idx = int(counts.argmin())
    minority_frac = float(counts[min_idx] / total)

    imbalanced = minority_frac < IMBALANCE_THRESHOLD
    warning = None
    if imbalanced:
        warning = (
            f"Class imbalance detected: '{unique[min_idx]}' represents only "
            f"{minority_frac * 100:.1f}% of the training set. "
            "Accuracy may not adequately represent model performance. "
            "Consider F1, precision, or recall as primary metrics."
        )

    return {
        "imbalanced": imbalanced,
        "minority_class": str(unique[min_idx]),
        "minority_fraction": round(minority_frac, 4),
        "class_counts": class_counts,
        "warning": warning,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 8. Model definitions
# ══════════════════════════════════════════════════════════════════════════════

def _classification_model_registry(random_state: int) -> dict:
    """Return dict of {name: estimator} for classification."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            solver="lbfgs",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            random_state=random_state,
            eval_metric="logloss",
            verbosity=0,
        )
    return models


def _regression_model_registry(random_state: int) -> dict:
    """Return dict of {name: estimator} for regression."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=100,
            random_state=random_state,
            verbosity=0,
        )
    return models


# ══════════════════════════════════════════════════════════════════════════════
# 9. Single-model training
# ══════════════════════════════════════════════════════════════════════════════

def _train_single_model(
    name: str,
    estimator,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
    problem_type: str,
    class_names: list[str],
    run_cv: bool,
    n_folds: int,
    random_state: int,
) -> dict:
    """Train, evaluate, and optionally cross-validate one model."""
    model_warnings: list[str] = []
    base = {
        "model_name":       name,
        "problem_type":     problem_type,
        "training_samples": int(len(X_train)),
        "testing_samples":  int(len(X_test)),
        "skipped":          False,
        "skip_reason":      None,
        "error":            None,
        "warnings":         model_warnings,
    }

    try:
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model",        estimator),
        ])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        # Probabilities (for ROC-AUC, not always available)
        y_proba = None
        if problem_type == "classification" and hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X_test)
            except Exception:
                pass

        # Metrics
        if problem_type == "classification":
            eval_result = compute_classification_metrics(
                y_test, y_pred, y_proba, class_names, name
            )
        else:
            eval_result = compute_regression_metrics(y_test, y_pred)

        # Feature importance
        fitted_preprocessor = pipeline.named_steps["preprocessor"]
        feat_names = get_feature_names(fitted_preprocessor, numerical_cols, categorical_cols)
        importance = _extract_importance(
            pipeline.named_steps["model"], feat_names,
            numerical_cols, categorical_cols, problem_type, name
        )

        # Cross-validation (uses whole X/y before split for CV score)
        cv_result = None
        if run_cv:
            import copy
            cv_pipeline = Pipeline([
                ("preprocessor", copy.deepcopy(preprocessor)),
                ("model",        copy.deepcopy(estimator)),
            ])
            all_X = pd.concat([X_train, X_test])
            all_y = np.concatenate([y_train, y_test])
            cv_result = run_cross_validation(
                cv_pipeline, all_X, all_y, problem_type, n_folds, random_state
            )

        # Actual vs predicted for regression
        predictions = {
            "y_true": [float(v) for v in y_test],
            "y_pred": [float(v) for v in y_pred],
        }

        return {
            **base,
            **eval_result,
            "feature_importance": importance,
            "cross_validation":   cv_result,
            "predictions":        predictions,
        }

    except Exception as exc:
        return {
            **base,
            "skipped": True,
            "skip_reason": f"Training failed: {type(exc).__name__}: {exc}",
            "error":   str(exc),
            "metrics": {},
            "confusion_matrix": None,
            "classification_report": None,
            "feature_importance": [],
            "cross_validation":   None,
            "predictions":        {"y_true": [], "y_pred": []},
        }


def _extract_importance(
    model,
    feat_names: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
    problem_type: str,
    model_name: str,
) -> list[dict]:
    """Extract and aggregate feature importances from a fitted estimator."""
    raw_importances: np.ndarray | None = None

    if hasattr(model, "feature_importances_"):
        raw_importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim == 1:
            raw_importances = np.abs(coef)
        else:
            raw_importances = np.abs(coef).mean(axis=0)

    if raw_importances is None or len(raw_importances) != len(feat_names):
        return []

    return aggregate_feature_importance(
        feat_names, raw_importances.tolist(), numerical_cols, categorical_cols
    )


# ══════════════════════════════════════════════════════════════════════════════
# 10. Multi-model training
# ══════════════════════════════════════════════════════════════════════════════

def train_classification_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    numerical_cols: list[str],
    categorical_cols: list[str],
    class_names: list[str],
    models_to_run: list[str] | None = None,
    run_cv: bool = True,
    n_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[dict]:
    """Train all (selected) classification models and return results list."""
    registry = _classification_model_registry(random_state)
    if models_to_run:
        registry = {k: v for k, v in registry.items() if k in models_to_run}

    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    results = []
    for name, estimator in registry.items():
        import copy
        result = _train_single_model(
            name=name,
            estimator=copy.deepcopy(estimator),
            preprocessor=copy.deepcopy(preprocessor),
            X_train=X_train, y_train=y_train,
            X_test=X_test,   y_test=y_test,
            feature_cols=numerical_cols + categorical_cols,
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols,
            problem_type="classification",
            class_names=class_names,
            run_cv=run_cv, n_folds=n_folds, random_state=random_state,
        )
        results.append(result)

    if not XGBOOST_AVAILABLE and (models_to_run is None or "XGBoost" in models_to_run):
        results.append({
            "model_name": "XGBoost",
            "problem_type": "classification",
            "skipped": True,
            "skip_reason": "XGBoost is not installed.",
            "error": None, "warnings": [],
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "metrics": {}, "confusion_matrix": None,
            "classification_report": None, "feature_importance": [],
            "cross_validation": None, "predictions": {"y_true": [], "y_pred": []},
        })

    return results


def train_regression_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    numerical_cols: list[str],
    categorical_cols: list[str],
    models_to_run: list[str] | None = None,
    run_cv: bool = True,
    n_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[dict]:
    """Train all (selected) regression models and return results list."""
    registry = _regression_model_registry(random_state)
    if models_to_run:
        registry = {k: v for k, v in registry.items() if k in models_to_run}

    preprocessor = build_preprocessor(numerical_cols, categorical_cols)
    results = []
    for name, estimator in registry.items():
        import copy
        result = _train_single_model(
            name=name,
            estimator=copy.deepcopy(estimator),
            preprocessor=copy.deepcopy(preprocessor),
            X_train=X_train, y_train=y_train,
            X_test=X_test,   y_test=y_test,
            feature_cols=numerical_cols + categorical_cols,
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols,
            problem_type="regression",
            class_names=[],
            run_cv=run_cv, n_folds=n_folds, random_state=random_state,
        )
        results.append(result)

    if not XGBOOST_AVAILABLE and (models_to_run is None or "XGBoost" in models_to_run):
        results.append({
            "model_name": "XGBoost",
            "problem_type": "regression",
            "skipped": True,
            "skip_reason": "XGBoost is not installed.",
            "error": None, "warnings": [],
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "metrics": {}, "feature_importance": [],
            "cross_validation": None, "predictions": {"y_true": [], "y_pred": []},
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 11. Main experiment orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def run_ml_experiment(
    df: pd.DataFrame,
    profile: dict,
    target_col: str,
    problem_type_override: str | None = None,
    config: dict | None = None,
) -> dict:
    """
    Full ML experiment: detect → split → preprocess → train → evaluate.

    Parameters
    ----------
    df                    : dataset
    profile               : from modules.profiler.profile_dataset()
    target_col            : name of the target column
    problem_type_override : "classification" or "regression" (user override)
    config                : {
        "test_size":     float  (default 0.20),
        "random_state":  int    (default 42),
        "cv_folds":      int    (default 5),
        "run_cv":        bool   (default True),
        "models":        list[str] | None,
    }

    Returns
    -------
    Full experiment result dict (Evidence Layer compatible).
    """
    if config is None:
        config = {}
    test_size    = float(config.get("test_size",    DEFAULT_TEST_SIZE))
    random_state = int(  config.get("random_state", DEFAULT_RANDOM_STATE))
    cv_folds     = int(  config.get("cv_folds",     DEFAULT_CV_FOLDS))
    run_cv       = bool( config.get("run_cv",       True))
    models_to_run = config.get("models", None)

    experiment_warnings: list[str] = []

    # ── Problem type detection ────────────────────────────────────────────
    detection = detect_problem_type(df[target_col])
    problem_type = problem_type_override or detection["problem_type"]

    # ── Feature identification ────────────────────────────────────────────
    feat_info = identify_features(df, target_col, profile)
    numerical_cols   = feat_info["numerical"]
    categorical_cols = feat_info["categorical"]
    excluded         = feat_info["excluded"]

    for ex in excluded:
        experiment_warnings.append(f"Excluded '{ex['column']}': {ex['reason']}")

    if not numerical_cols and not categorical_cols:
        return {
            "error": "No usable features found after exclusion.",
            "target_col": target_col,
            "problem_type": problem_type,
        }

    feature_cols = numerical_cols + categorical_cols

    # ── Split ─────────────────────────────────────────────────────────────
    try:
        split = split_data(
            df, target_col, feature_cols, problem_type,
            test_size, random_state
        )
    except ValueError as e:
        return {"error": str(e), "target_col": target_col, "problem_type": problem_type}

    experiment_warnings.extend(split["warnings"])

    X_train = split["X_train"]
    X_test  = split["X_test"]
    y_train = split["y_train"]
    y_test  = split["y_test"]
    class_names = split["class_names"]

    # ── Class imbalance ───────────────────────────────────────────────────
    imbalance_info = None
    if problem_type == "classification":
        imbalance_info = detect_class_imbalance(y_train)
        if imbalance_info["warning"]:
            experiment_warnings.append(imbalance_info["warning"])

    # ── Train models ──────────────────────────────────────────────────────
    if problem_type == "classification":
        model_results = train_classification_models(
            X_train, y_train, X_test, y_test,
            numerical_cols, categorical_cols, class_names,
            models_to_run=models_to_run,
            run_cv=run_cv, n_folds=cv_folds, random_state=random_state,
        )
    else:
        model_results = train_regression_models(
            X_train, y_train, X_test, y_test,
            numerical_cols, categorical_cols,
            models_to_run=models_to_run,
            run_cv=run_cv, n_folds=cv_folds, random_state=random_state,
        )

    # ── Best model heuristic ──────────────────────────────────────────────
    best_model, best_metric = _find_best_model(model_results, problem_type)

    return {
        # Context
        "target_col":          target_col,
        "problem_type":        problem_type,
        "classification_type": detection.get("classification_type"),
        "detection":           detection,
        "overridden":          problem_type_override is not None,
        # Features
        "features": {
            "numerical":   numerical_cols,
            "categorical": categorical_cols,
            "excluded":    excluded,
            "total":       len(feature_cols),
        },
        # Split
        "split": {
            "train_size":    split["train_size"],
            "test_size":     split["test_size"],
            "total_size":    split["total_size"],
            "test_ratio":    test_size,
            "random_state":  random_state,
            "stratified":    split["stratified"],
        },
        # Configuration
        "config": {
            "cv_folds":     cv_folds,
            "run_cv":       run_cv,
            "models_selected": models_to_run,
        },
        # Results
        "class_imbalance": imbalance_info,
        "model_results":   model_results,
        "best_model":      best_model,
        "best_metric":     best_metric,
        "warnings":        experiment_warnings,
        "error":           None,
    }


def _find_best_model(results: list[dict], problem_type: str) -> tuple[str | None, str | None]:
    """Return (model_name, metric_used) for the best model by primary metric."""
    valid = [r for r in results if not r.get("skipped") and r.get("metrics")]
    if not valid:
        return None, None

    if problem_type == "classification":
        primary = "f1"
        scored = [(r["model_name"], r["metrics"].get(primary)) for r in valid]
    else:
        primary = "rmse"
        # Lower RMSE is better
        scored = [(r["model_name"], r["metrics"].get(primary)) for r in valid]
        scored = [(n, v) for n, v in scored if v is not None]
        if not scored:
            return None, None
        best = min(scored, key=lambda x: x[1])
        return best[0], primary

    scored = [(n, v) for n, v in scored if v is not None]
    if not scored:
        return None, None
    best = max(scored, key=lambda x: x[1])
    return best[0], primary


# ── Private helpers ───────────────────────────────────────────────────────────

def _safe_metric(fn, *args, **kwargs) -> float | None:
    try:
        return round(float(fn(*args, **kwargs)), 6)
    except Exception:
        return None
