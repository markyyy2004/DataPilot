"""
ml_lab.py — Machine Learning Lab page
Phase 5

Allows the user to:
  1. Select a target column and (optionally) override the detected problem type
  2. Configure the experiment (test size, random seed, CV folds, model selection)
  3. Train all selected models and view a comparison table
  4. Drill into per-model metrics, confusion matrix / residual plot, CV scores,
     and aggregated feature importance
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.ml_engine import (
    DEFAULT_CV_FOLDS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    XGBOOST_AVAILABLE,
    detect_problem_type,
    run_ml_experiment,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _cache_key(filename: str, target: str, config: dict) -> str:
    payload = json.dumps({"f": filename, "t": target, "c": config}, sort_keys=True)
    return hashlib.md5(payload.encode()).hexdigest()


def _primary_metric(result: dict) -> tuple[str, float | None]:
    """Return (metric_label, value) for the best-metric display."""
    pt = result.get("problem_type", "")
    m = result.get("metrics", {})
    if pt == "classification":
        return "F1", m.get("f1")
    return "RMSE", m.get("rmse")


def _fmt(val, decimals: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}"


# ── Main render ───────────────────────────────────────────────────────────────

def render() -> None:
    st.header("🤖 ML Lab")

    # ── Guard: need a dataset ─────────────────────────────────────────────
    df: pd.DataFrame | None = st.session_state.get("df")
    profile: dict | None = st.session_state.get("profile")
    filename: str = st.session_state.get("filename", "dataset")

    if df is None or profile is None:
        st.info("Upload a dataset in **Dataset Overview** to use the ML Lab.")
        return

    # ── Target selection ──────────────────────────────────────────────────
    st.subheader("1. Target Selection")

    all_cols = list(df.columns)
    default_idx = 0
    # Pre-select last column as a sensible default
    if all_cols:
        default_idx = len(all_cols) - 1

    target_col = st.selectbox(
        "Select target (dependent) column",
        all_cols,
        index=default_idx,
        help="The column you want to predict.",
    )

    if target_col:
        detection = detect_problem_type(df[target_col])
        pt_detected = detection["problem_type"]
        ct = detection.get("classification_type") or ""
        det_label = f"{pt_detected.capitalize()}"
        if ct:
            det_label += f" ({ct})"
        st.info(
            f"**Detected:** {det_label} — {detection['reason']}",
        )

        override_options = ["Auto (use detection)", "Classification", "Regression"]
        override_sel = st.selectbox(
            "Override problem type",
            override_options,
            index=0,
            help="Override only if the automatic detection is incorrect.",
        )
        if override_sel == "Auto (use detection)":
            problem_type_override: str | None = None
        else:
            problem_type_override = override_sel.lower()

    st.divider()

    # ── Configuration ─────────────────────────────────────────────────────
    st.subheader("2. Configuration")

    col1, col2, col3 = st.columns(3)
    with col1:
        test_size = st.slider(
            "Test set size",
            min_value=0.10,
            max_value=0.40,
            value=DEFAULT_TEST_SIZE,
            step=0.05,
            format="%.0f%%",
            help="Fraction of data held out for testing.",
        )
        # Slider gives 0.10–0.40; show as percentage label only
        st.caption(f"Test: {test_size*100:.0f}% · Train: {(1-test_size)*100:.0f}%")

    with col2:
        random_state = st.number_input(
            "Random seed",
            min_value=0,
            max_value=9999,
            value=DEFAULT_RANDOM_STATE,
            step=1,
            help="Seed for reproducibility.",
        )

    with col3:
        cv_folds = st.slider(
            "CV folds",
            min_value=2,
            max_value=10,
            value=DEFAULT_CV_FOLDS,
            step=1,
            help="Number of cross-validation folds (requires ≥50 samples).",
        )

    run_cv = st.checkbox("Run cross-validation", value=True)

    st.markdown("**Models to train**")
    available_models = ["Logistic Regression", "Random Forest"]
    if XGBOOST_AVAILABLE:
        available_models.append("XGBoost")

    model_cols = st.columns(len(available_models))
    selected_models: list[str] = []
    for i, model_name in enumerate(available_models):
        with model_cols[i]:
            if st.checkbox(model_name, value=True, key=f"model_cb_{model_name}"):
                selected_models.append(model_name)

    if not selected_models:
        st.warning("Select at least one model to train.")

    st.divider()

    # ── Train button ──────────────────────────────────────────────────────
    st.subheader("3. Train Models")

    config = {
        "test_size":    float(test_size),
        "random_state": int(random_state),
        "cv_folds":     int(cv_folds),
        "run_cv":       run_cv,
        "models":       selected_models if selected_models else None,
    }
    ck = _cache_key(filename, target_col, config)

    cached = st.session_state.get("ml_results")
    cache_valid = (
        cached is not None
        and st.session_state.get("ml_cache_key") == ck
    )

    train_btn = st.button(
        "Train Models",
        type="primary",
        disabled=(not target_col or not selected_models),
    )

    if train_btn or cache_valid:
        if train_btn or not cache_valid:
            with st.spinner("Training models — this may take a moment…"):
                results = run_ml_experiment(
                    df=df,
                    profile=profile,
                    target_col=target_col,
                    problem_type_override=problem_type_override,
                    config=config,
                )
            st.session_state["ml_results"]   = results
            st.session_state["ml_cache_key"] = ck
        else:
            results = cached

        _render_results(results)


# ── Results rendering ─────────────────────────────────────────────────────────

def _render_results(results: dict) -> None:
    st.divider()

    # Top-level error
    if results.get("error"):
        st.error(f"Experiment failed: {results['error']}")
        return

    # Warnings
    for w in results.get("warnings", []):
        st.warning(w)

    # Experiment summary
    pt = results["problem_type"]
    ct = results.get("classification_type") or ""
    feat_info = results.get("features", {})
    split_info = results.get("split", {})

    with st.expander("Experiment summary", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Problem type", pt.capitalize() + (f" ({ct})" if ct else ""))
        c2.metric("Features used", feat_info.get("total", "?"))
        c3.metric("Train samples", split_info.get("train_size", "?"))
        c4.metric("Test samples", split_info.get("test_size", "?"))

        exc = feat_info.get("excluded", [])
        if exc:
            st.markdown("**Excluded features:**")
            for ex in exc:
                st.caption(f"- `{ex['column']}`: {ex['reason']}")

        imb = results.get("class_imbalance")
        if imb and imb.get("imbalanced"):
            st.warning(imb["warning"])

    # ── Model comparison table ────────────────────────────────────────────
    st.subheader("Model Comparison")
    model_results: list[dict] = results.get("model_results", [])
    best_model_name: str | None = results.get("best_model")

    _render_comparison_table(model_results, pt, best_model_name)

    # ── Per-model detail tabs ─────────────────────────────────────────────
    st.subheader("Model Details")
    valid_results = [r for r in model_results if not r.get("skipped")]
    if not valid_results:
        st.info("No models trained successfully.")
        return

    tab_labels = [r["model_name"] for r in valid_results]
    tabs = st.tabs(tab_labels)

    for tab, model_result in zip(tabs, valid_results):
        with tab:
            _render_model_detail(model_result, pt, best_model_name)

    # Skipped models
    skipped = [r for r in model_results if r.get("skipped")]
    if skipped:
        with st.expander("Skipped models"):
            for r in skipped:
                st.caption(f"**{r['model_name']}**: {r.get('skip_reason', 'Unknown reason')}")


def _render_comparison_table(
    model_results: list[dict],
    problem_type: str,
    best_model_name: str | None,
) -> None:
    rows = []
    for r in model_results:
        if r.get("skipped"):
            continue
        name = r["model_name"]
        m = r.get("metrics", {})
        cv = r.get("cross_validation")
        row: dict = {"Model": ("⭐ " if name == best_model_name else "") + name}

        if problem_type == "classification":
            row["Accuracy"] = _fmt(m.get("accuracy"))
            row["Precision"] = _fmt(m.get("precision"))
            row["Recall"] = _fmt(m.get("recall"))
            row["F1"] = _fmt(m.get("f1"))
            row["ROC-AUC"] = _fmt(m.get("roc_auc"))
        else:
            row["MAE"] = _fmt(m.get("mae"))
            row["RMSE"] = _fmt(m.get("rmse"))
            row["R²"] = _fmt(m.get("r2"))

        if cv:
            cv_mean = cv.get("mean")
            cv_std = cv.get("std")
            if cv_mean is not None and cv_std is not None:
                row["CV Score (mean±std)"] = f"{cv_mean:.4f} ± {cv_std:.4f}"
            elif cv.get("error"):
                row["CV Score (mean±std)"] = "Error"
            else:
                row["CV Score (mean±std)"] = "—"
        else:
            row["CV Score (mean±std)"] = "—"

        rows.append(row)

    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No model results to display.")


def _render_model_detail(
    r: dict,
    problem_type: str,
    best_model_name: str | None,
) -> None:
    name = r["model_name"]
    model_key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "model"
    is_best = name == best_model_name

    if is_best:
        st.success(f"⭐ **{name}** — Best model by primary metric")

    # Sub-tabs per model
    sub_labels = ["Metrics"]
    if problem_type == "classification":
        sub_labels.append("Confusion Matrix")
    else:
        sub_labels.append("Actual vs Predicted")
    sub_labels += ["Feature Importance", "Cross-Validation"]

    sub_tabs = st.tabs(sub_labels)

    # ── Metrics ───────────────────────────────────────────────────────────
    with sub_tabs[0]:
        _render_metrics(r, problem_type)

    # ── Confusion matrix / residuals ──────────────────────────────────────
    with sub_tabs[1]:
        if problem_type == "classification":
            _render_confusion_matrix(r, model_key)
        else:
            _render_actual_vs_predicted(r, model_key)

    # ── Feature importance ────────────────────────────────────────────────
    with sub_tabs[2]:
        _render_feature_importance(r, model_key)

    # ── Cross-validation ──────────────────────────────────────────────────
    with sub_tabs[3]:
        _render_cross_validation(r, model_key)


def _render_metrics(r: dict, problem_type: str) -> None:
    m = r.get("metrics", {})

    if problem_type == "classification":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  _fmt(m.get("accuracy")))
        c2.metric("Precision", _fmt(m.get("precision")))
        c3.metric("Recall",    _fmt(m.get("recall")))
        c4.metric("F1",        _fmt(m.get("f1")))

        if m.get("roc_auc") is not None:
            st.metric("ROC-AUC", _fmt(m.get("roc_auc")))

        report = r.get("classification_report")
        if report:
            with st.expander("Full classification report"):
                st.code(report, language=None)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE",  _fmt(m.get("mae")))
        c2.metric("MSE",  _fmt(m.get("mse")))
        c3.metric("RMSE", _fmt(m.get("rmse")))
        c4.metric("R²",   _fmt(m.get("r2")))


def _render_confusion_matrix(r: dict, model_key: str = "") -> None:
    cm_data = r.get("confusion_matrix")
    # class names are not stored in per-model result — recover from classification_report
    if cm_data is None:
        st.info("Confusion matrix not available.")
        return

    cm = np.array(cm_data)
    # Try to infer class labels from report (fallback to integers)
    report = r.get("classification_report", "")
    # Parse class labels from the first lines of the report
    class_labels = _parse_class_labels(report, len(cm))

    fig = px.imshow(
        cm,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        x=class_labels,
        y=class_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Confusion Matrix",
    )
    fig.update_layout(height=400)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"ml_cm_{model_key}" if model_key else None,
    )


def _parse_class_labels(report: str, n: int) -> list[str]:
    """Best-effort parse of class names from sklearn classification_report."""
    if not report:
        return [str(i) for i in range(n)]
    lines = report.strip().split("\n")
    labels = []
    for line in lines[2:]:  # skip header lines
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] in ("accuracy", "macro", "weighted"):
            break
        # First token is the label
        labels.append(parts[0])
        if len(labels) == n:
            break
    return labels if len(labels) == n else [str(i) for i in range(n)]


def _render_actual_vs_predicted(r: dict, model_key: str = "") -> None:
    preds = r.get("predictions", {})
    y_true = preds.get("y_true", [])
    y_pred = preds.get("y_pred", [])

    if not y_true or not y_pred:
        st.info("Prediction data not available.")
        return

    df_plot = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
    fig = px.scatter(
        df_plot,
        x="Actual",
        y="Predicted",
        opacity=0.6,
        title="Actual vs Predicted",
        labels={"Actual": "Actual value", "Predicted": "Predicted value"},
    )
    # Perfect-prediction line
    lo = min(min(y_true), min(y_pred))
    hi = max(max(y_true), max(y_pred))
    fig.add_trace(
        go.Scatter(
            x=[lo, hi], y=[lo, hi],
            mode="lines",
            line={"dash": "dash", "color": "red"},
            name="Perfect fit",
        )
    )
    fig.update_layout(height=400)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"ml_avp_{model_key}" if model_key else None,
    )

    # Residual plot
    residuals = [p - a for a, p in zip(y_true, y_pred)]
    df_res = pd.DataFrame({"Predicted": y_pred, "Residual": residuals})
    fig_res = px.scatter(
        df_res, x="Predicted", y="Residual",
        opacity=0.6,
        title="Residuals vs Predicted",
        labels={"Residual": "Residual (Predicted − Actual)"},
    )
    fig_res.add_hline(y=0, line_dash="dash", line_color="red")
    fig_res.update_layout(height=350)
    st.plotly_chart(
        fig_res,
        use_container_width=True,
        key=f"ml_res_{model_key}" if model_key else None,
    )


def _render_feature_importance(r: dict, model_key: str = "") -> None:
    fi: list[dict] = r.get("feature_importance", [])

    if not fi:
        st.info("Feature importance not available for this model.")
        return

    df_fi = pd.DataFrame(fi).sort_values("importance", ascending=True)
    # Show top 20
    if len(df_fi) > 20:
        df_fi = df_fi.tail(20)
        st.caption("Showing top 20 features.")

    fig = px.bar(
        df_fi,
        x="importance",
        y="feature",
        orientation="h",
        title="Feature Importance (aggregated)",
        labels={"importance": "Importance", "feature": "Feature"},
    )
    fig.update_layout(height=max(300, len(df_fi) * 25 + 100))
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"ml_fi_{model_key}" if model_key else None,
    )


def _render_cross_validation(r: dict, model_key: str = "") -> None:
    cv = r.get("cross_validation")

    if cv is None:
        st.info(
            "Cross-validation was not run. "
            "This may be because the dataset has fewer than 50 samples, "
            "or CV was disabled in the configuration."
        )
        return

    if cv.get("error"):
        st.warning(f"Cross-validation error: {cv['error']}")
        return

    scores = cv.get("scores", [])
    mean   = cv.get("mean")
    std    = cv.get("std")
    metric = cv.get("scoring", "score")
    folds  = cv.get("n_folds", len(scores))

    st.markdown(
        f"**{folds}-Fold CV** · Metric: `{metric}`"
    )

    c1, c2 = st.columns(2)
    c1.metric("Mean CV score", _fmt(mean))
    c2.metric("Std deviation", _fmt(std))

    if scores:
        df_cv = pd.DataFrame({
            "Fold": [f"Fold {i+1}" for i in range(len(scores))],
            "Score": scores,
        })
        fig = px.bar(
            df_cv, x="Fold", y="Score",
            title=f"CV Scores per Fold ({metric})",
            labels={"Score": metric.replace("_", " ").title()},
        )
        if mean is not None:
            fig.add_hline(
                y=mean, line_dash="dash",
                annotation_text=f"Mean: {mean:.4f}",
            )
        fig.update_layout(height=300)
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"ml_cv_{model_key}" if model_key else None,
        )
