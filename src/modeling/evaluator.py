"""
evaluator.py
Layer 4: Modeling - Evaluation

Loads OOF predictions and SHAP values from train.py outputs and produces:
  1. AUC-ROC curve (OOF blended)
  2. Precision-Recall curve (OOF blended)
  3. Confusion matrix (at 0.5 threshold)
  4. Global SHAP feature importance table
  5. Per-fold AUC-ROC summary

All outputs are saved to data/models/evaluation/ as CSV files (no plots —
consistent with project convention of no visualisations unless requested).
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)

PARQUET_PATH = "data/features/episode_features.parquet"
MODEL_DIR = "data/models"
EVAL_DIR = "data/models/evaluation"
META_PATH = "data/models/training_meta.json"


def main():
    os.makedirs(EVAL_DIR, exist_ok=True)

    # Load data
    df = pd.read_parquet(PARQUET_PATH)
    y = df["high_risk"].values

    oof_probs = np.load(os.path.join(MODEL_DIR, "oof_probs.npy"))
    shap_values = np.load(os.path.join(MODEL_DIR, "oof_shap_values.npy"))

    with open(META_PATH) as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]

    # --- 1. AUC-ROC ---
    oof_auc = roc_auc_score(y, oof_probs)
    fpr, tpr, roc_thresh = roc_curve(y, oof_probs)
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresh})
    roc_df.to_csv(os.path.join(EVAL_DIR, "roc_curve.csv"), index=False)
    print(f"Blended OOF AUC-ROC: {oof_auc:.4f}")

    # --- 2. Precision-Recall ---
    avg_precision = average_precision_score(y, oof_probs)
    precision, recall, pr_thresh = precision_recall_curve(y, oof_probs)
    pr_df = pd.DataFrame({
        "precision": precision[:-1],
        "recall": recall[:-1],
        "threshold": pr_thresh
    })
    pr_df.to_csv(os.path.join(EVAL_DIR, "pr_curve.csv"), index=False)
    print(f"Average Precision (PR AUC): {avg_precision:.4f}")

    # --- 3. Confusion matrix at 0.5 threshold ---
    y_pred = (oof_probs >= 0.5).astype(int)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    cm_df = pd.DataFrame({
        "metric": ["TN", "FP", "FN", "TP", "Precision", "Recall", "F1"],
        "value": [
            tn, fp, fn, tp,
            round(tp / (tp + fp) if (tp + fp) > 0 else 0, 4),
            round(tp / (tp + fn) if (tp + fn) > 0 else 0, 4),
            round(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0, 4),
        ]
    })
    cm_df.to_csv(os.path.join(EVAL_DIR, "confusion_matrix.csv"), index=False)

    print(f"\nConfusion matrix (threshold=0.5):")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")
    print(f"  Precision: {cm_df[cm_df.metric=='Precision'].value.values[0]}")
    print(f"  Recall:    {cm_df[cm_df.metric=='Recall'].value.values[0]}")
    print(f"  F1:        {cm_df[cm_df.metric=='F1'].value.values[0]}")

    # --- 4. SHAP global importance ---
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
        "rank": range(1, len(feature_cols) + 1)
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df["rank"] = range(1, len(shap_df) + 1)
    shap_df.to_csv(os.path.join(EVAL_DIR, "shap_importance.csv"), index=False)

    print(f"\nTop 10 features by mean |SHAP|:")
    print(shap_df[["rank", "feature", "mean_abs_shap"]].head(10).to_string(index=False))

    # --- 5. Per-fold summary ---
    fold_df = pd.DataFrame({
        "fold": list(range(len(meta["per_fold_aucs"]))),
        "auc_roc": meta["per_fold_aucs"]
    })
    fold_df.loc[len(fold_df)] = ["mean", round(np.mean(meta["per_fold_aucs"]), 4)]
    fold_df.loc[len(fold_df)] = ["std", round(np.std(meta["per_fold_aucs"]), 4)]
    fold_df.loc[len(fold_df)] = ["oof_blended", round(oof_auc, 4)]
    fold_df.to_csv(os.path.join(EVAL_DIR, "fold_summary.csv"), index=False)

    print(f"\nPer-fold AUC-ROC: {meta['per_fold_aucs']}")
    print(f"Mean ± Std: {np.mean(meta['per_fold_aucs']):.4f} ± {np.std(meta['per_fold_aucs']):.4f}")

    # --- 6. Episode-level predictions (for Streamlit dashboard) ---
    pred_df = df[["episode_id", "show_id", "duration_bucket", "high_risk"]].copy()
    pred_df["oof_prob"] = oof_probs
    pred_df["predicted_label"] = y_pred
    pred_df["correct"] = (pred_df["high_risk"] == pred_df["predicted_label"]).astype(int)
    pred_df.to_csv(os.path.join(EVAL_DIR, "episode_predictions.csv"), index=False)

    print(f"\nAll evaluation outputs saved to {EVAL_DIR}/")
    print(f"  roc_curve.csv, pr_curve.csv, confusion_matrix.csv")
    print(f"  shap_importance.csv, fold_summary.csv, episode_predictions.csv")


if __name__ == "__main__":
    main()