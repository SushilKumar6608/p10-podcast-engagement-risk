"""
03_model_insights.py
Layer 6: Model Insights

Displays SHAP global importance, per-fold AUC-ROC results,
confusion matrix, and OOF prediction breakdown per episode.
"""

import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Insights", page_icon="📊", layout="wide")

META_PATH = "data/models/training_meta.json"
SHAP_CSV = "data/models/evaluation/shap_importance.csv"
FOLD_CSV = "data/models/evaluation/fold_summary.csv"
CM_CSV = "data/models/evaluation/confusion_matrix.csv"
PRED_CSV = "data/models/evaluation/episode_predictions.csv"
ROC_CSV = "data/models/evaluation/roc_curve.csv"
PR_CSV = "data/models/evaluation/pr_curve.csv"

st.title("📊 Model Insights")
st.caption("XGBoost OOF ensemble — GroupKFold by show_id — 5 folds")


@st.cache_data
def load_all():
    with open(META_PATH) as f:
        meta = json.load(f)
    shap_df = pd.read_csv(SHAP_CSV)
    fold_df = pd.read_csv(FOLD_CSV)
    cm_df = pd.read_csv(CM_CSV)
    pred_df = pd.read_csv(PRED_CSV)
    roc_df = pd.read_csv(ROC_CSV)
    pr_df = pd.read_csv(PR_CSV)
    return meta, shap_df, fold_df, cm_df, pred_df, roc_df, pr_df


meta, shap_df, fold_df, cm_df, pred_df, roc_df, pr_df = load_all()

# --- Top-level metrics ---
st.markdown("---")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("OOF AUC-ROC", f"{meta['oof_auc']:.4f}")
fold_aucs = meta["per_fold_aucs"]
c2.metric("Mean Fold AUC", f"{np.mean(fold_aucs):.4f}")
c3.metric("Fold Std", f"{np.std(fold_aucs):.4f}")
pr_auc_row = pr_df  # used below
cm_vals = {r["metric"]: r["value"] for _, r in cm_df.iterrows()}
c4.metric("Precision (t=0.5)", f"{cm_vals['Precision']:.3f}")
c5.metric("Recall (t=0.5)", f"{cm_vals['Recall']:.3f}")

st.markdown("---")

# --- Per-fold AUC ---
st.subheader("Per-Fold AUC-ROC")
fold_display = fold_df[fold_df["fold"].astype(str).str.isnumeric()].copy()
fold_display["fold"] = fold_display["fold"].astype(int)
fold_display["show(s) validated"] = fold_display["fold"].map({
    0: "welcome_to_night_vale + npr_politics",
    1: "darknet_diaries + my_brother_my_brother_and_me",
    2: "the_moth",
    3: "ten_percent_happier",
    4: "the_daily",
})
fold_display = fold_display.rename(columns={"auc_roc": "AUC-ROC"})
st.dataframe(fold_display[["fold", "show(s) validated", "AUC-ROC"]], width='stretch')
st.caption("GroupKFold ensures no show appears in both train and validation within any fold.")

st.markdown("---")

# --- Confusion matrix ---
st.subheader("Confusion Matrix (threshold = 0.5)")
tn = int(cm_vals["TN"])
fp = int(cm_vals["FP"])
fn = int(cm_vals["FN"])
tp = int(cm_vals["TP"])

cm_table = pd.DataFrame(
    [[f"TN = {tn}", f"FP = {fp}"], [f"FN = {fn}", f"TP = {tp}"]],
    index=["Actual: Low Risk", "Actual: High Risk"],
    columns=["Predicted: Low Risk", "Predicted: High Risk"]
)
st.dataframe(cm_table, width='stretch')
st.caption(
    f"F1 = {cm_vals['F1']:.3f} | "
    f"Precision = {cm_vals['Precision']:.3f} | "
    f"Recall = {cm_vals['Recall']:.3f} | "
    "Note: lower threshold (e.g. 0.35) would improve recall at cost of precision."
)

st.markdown("---")

# --- SHAP importance ---
st.subheader("Global Feature Importance (Mean |SHAP|)")
st.dataframe(
    shap_df[["rank", "feature", "mean_abs_shap"]].style.format({"mean_abs_shap": "{:.4f}"}),
    width='stretch'
)
st.caption("SHAP values computed via TreeExplainer on OOF validation sets — no data leakage.")

st.markdown("---")

# --- OOF prediction breakdown ---
st.subheader("Episode-Level OOF Predictions")
show_filter = st.selectbox("Filter by show", ["All"] + sorted(pred_df["show_id"].unique().tolist()))
pred_view = pred_df.copy()
if show_filter != "All":
    pred_view = pred_view[pred_view["show_id"] == show_filter]

pred_view = pred_view.sort_values("oof_prob", ascending=False).reset_index(drop=True)
pred_view["correct"] = pred_view["correct"].map({1: "✅", 0: "❌"})
pred_view["high_risk"] = pred_view["high_risk"].map({1: "🔴 HIGH", 0: "🟢 LOW"})
pred_view["predicted_label"] = pred_view["predicted_label"].map({1: "HIGH", 0: "LOW"})

st.dataframe(
    pred_view[["episode_id", "show_id", "duration_bucket", "high_risk", "oof_prob", "predicted_label", "correct"]].style.format({"oof_prob": "{:.3f}"}),
    width='stretch',
    height=400
)