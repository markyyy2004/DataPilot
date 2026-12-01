"""
feature_importance.py — Feature importance and optional SHAP explanations
Phase 5

Public API
----------
compute_importance(model, X)
    Raw importance from a fitted estimator (no aggregation).

extract_importance(pipeline, feature_names, numerical_cols, categorical_cols)
    Aggregate OHE feature importances back to original column names.

try_shap_importance(pipeline, X_sample, feature_names, numerical_cols, categorical_cols)
    SHAP-based importance with graceful fallback when SHAP is unavailable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ── Public: raw importance ────────────────────────────────────────────────────

def compute_importance(model, X) -> list[dict]:
    """
    Return raw feature importances from a fitted estimator.

    Supports tree-based models (feature_importances_) and linear models
    (|coef_|).  Returns [] when the estimator provides no importance.

    Parameters
    ----------
    model : fitted sklearn estimator (not a Pipeline)
    X     : feature matrix — used only for column names if it's a DataFrame

    Returns
    -------
    List of {"feature": str, "importance": float}, sorted descending.
    """
    raw: np.ndarray | None = None

    if hasattr(model, "feature_importances_"):
        raw = np.array(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.array(model.coef_)
        raw = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw is None:
        return []

    # Column names
    if hasattr(X, "columns"):
        feat_names: list = list(X.columns)
    else:
        n = X.shape[1] if hasattr(X, "shape") else len(raw)
        feat_names = [f"feature_{i}" for i in range(n)]

    if len(raw) != len(feat_names):
        return []

    return [
        {"feature": str(name), "importance": round(float(imp), 6)}
        for name, imp in sorted(
            zip(feat_names, raw.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
    ]


# ── Public: aggregated importance from Pipeline ───────────────────────────────

def extract_importance(
    pipeline,
    feature_names: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> list[dict]:
    """
    Extract and aggregate feature importances from a fitted sklearn Pipeline.

    One-hot-encoded sub-features are summed back to their original column.

    Parameters
    ----------
    pipeline         : fitted Pipeline with at least a 'model' step
    feature_names    : post-preprocessor feature names (from get_feature_names)
    numerical_cols   : original numerical feature names
    categorical_cols : original categorical feature names

    Returns
    -------
    List of {"feature": str, "importance": float} sorted descending, or [].
    """
    # Accept a bare estimator or a Pipeline
    if hasattr(pipeline, "named_steps"):
        try:
            model = pipeline.named_steps["model"]
        except KeyError:
            model = pipeline
    else:
        model = pipeline

    raw: np.ndarray | None = None

    if hasattr(model, "feature_importances_"):
        raw = np.array(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.array(model.coef_)
        raw = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw is None or len(raw) != len(feature_names):
        return []

    from modules.ml_engine import aggregate_feature_importance
    return aggregate_feature_importance(
        feature_names, raw.tolist(), numerical_cols, categorical_cols
    )


# ── Public: SHAP importance ───────────────────────────────────────────────────

def try_shap_importance(
    pipeline,
    X_sample: pd.DataFrame,
    feature_names: list[str],
    numerical_cols: list[str],
    categorical_cols: list[str],
    max_samples: int = 100,
) -> dict:
    """
    Attempt SHAP-based feature importance.  Always returns a dict.

    Success
    -------
    {
        "available": True,
        "values":    [{"feature": str, "importance": float}, ...],
        "method":    "TreeExplainer" | "KernelExplainer",
        "n_samples": int,
    }

    Failure (SHAP not installed, unsupported model, or error)
    ---------
    {
        "available": False,
        "reason":    str,
    }

    Parameters
    ----------
    pipeline         : fitted sklearn Pipeline with 'preprocessor' + 'model' steps
    X_sample         : raw (pre-preprocessor) feature DataFrame
    feature_names    : post-preprocessor feature names
    numerical_cols   : original numerical column names
    categorical_cols : original categorical column names
    max_samples      : maximum rows passed to SHAP (performance cap)
    """
    if not SHAP_AVAILABLE:
        return {"available": False, "reason": "SHAP is not installed."}

    try:
        model = pipeline.named_steps["model"]
        preprocessor = pipeline.named_steps["preprocessor"]

        sample = X_sample.iloc[:max_samples]
        X_transformed = preprocessor.transform(sample)

        # Choose explainer
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_method = "TreeExplainer"
        else:
            background = shap.sample(X_transformed, min(50, len(X_transformed)))
            explainer = shap.KernelExplainer(model.predict, background)
            shap_method = "KernelExplainer"

        shap_values = explainer.shap_values(X_transformed)

        # Multi-class: shap_values is a list of arrays → mean absolute over classes
        if isinstance(shap_values, list):
            raw = np.abs(np.array(shap_values)).mean(axis=0).mean(axis=0)
        else:
            raw = np.abs(np.array(shap_values)).mean(axis=0)

        if raw.ndim > 1:
            raw = raw.mean(axis=0)

        if len(raw) != len(feature_names):
            return {
                "available": False,
                "reason": (
                    f"SHAP output length ({len(raw)}) != "
                    f"feature names length ({len(feature_names)})."
                ),
            }

        from modules.ml_engine import aggregate_feature_importance
        aggregated = aggregate_feature_importance(
            feature_names, raw.tolist(), numerical_cols, categorical_cols
        )

        return {
            "available": True,
            "values":    aggregated,
            "method":    shap_method,
            "n_samples": int(len(sample)),
        }

    except Exception as exc:
        return {"available": False, "reason": f"SHAP computation failed: {exc}"}
