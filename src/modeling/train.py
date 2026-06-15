"""
train.py
Layer 4: Modeling

Trains an XGBoost binary classifier to predict engagement risk (high_risk)
from the 19 trajectory and misalignment features assembled in feature_store.py.

Validation scheme: 5-fold GroupKFold split strictly by show_id, with a manual
stratified show-to-fold assignment to distribute positive examples (high_risk=1)
as evenly as possible across folds (standard GroupKFold is target-blind and
would concentrate positives unevenly given our 7-show, N=50 dataset).

All 5 fold models are retained and saved. Inference uses the blended average
of all 5 model probabilities (OOF ensemble). Per-fold AUC-ROC is reported
individually; blended OOF AUC-ROC is the primary evaluation metric.

SHAP TreeExplainer is run per fold; OOF SHAP values are concatenated to
produce a full-dataset SHAP matrix saved alongside the models.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

PARQUET_PATH = "data/features/episode_features.parquet"
MODEL_DIR = "data/models"

# --- Predictive feature columns (must match feature_store.py output) ---
FEATURE_COLS = [
    "wpm_mean", "wpm_std", "wpm_vel_mean", "wpm_vel_std",
    "wpm_acc_mean", "wpm_acc_std",
    "rms_mean", "rms_std", "rms_vel_mean", "rms_vel_std",
    "rms_acc_mean", "rms_acc_std",
    "pitch_mean", "pitch_std", "pitch_vel_mean", "pitch_vel_std",
    "pitch_acc_mean", "pitch_acc_std",
    "misalignment_ratio",
]
TARGET_COL = "high_risk"
GROUP_COL = "show_id"


# --- Calibrated XGBoost hyperparameters (Optimized for small-N generalization) ---
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 2,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 112 / 38,  # corrects 112:38 class imbalance
    "eval_metric": "logloss",
    "random_state": 42,
    "use_label_encoder": False,
}

N_FOLDS = 5

# --- Manual stratified show-to-fold assignment ---
# Shows sorted by high_risk_rate descending, round-robin into 5 folds.
# This ensures each fold contains at least some positive-contributing shows.
# Derived from label_construction.csv analysis (see findings.md Entry 4).
SHOW_TO_FOLD = {
    "welcome_to_night_vale": 0,          # 8 positives
    "npr_politics": 0,                   # 5 positives
    "darknet_diaries": 1,                # 4 positives
    "my_brother_my_brother_and_me": 1,   # 2 positives
    "the_moth": 2,                       # 5 positives
    "ten_percent_happier": 3,            # 7 positives
    "the_daily": 4,                      # 7 positives
}


def build_fold_assignments(df):
    """Map each episode's show_id to a fold index using the manual map."""
    return df[GROUP_COL].map(SHOW_TO_FOLD).values


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_parquet(PARQUET_PATH)
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    fold_assignments = build_fold_assignments(df)

    print(f"Dataset: {len(df)} episodes, {int(y.sum())} high_risk, "
          f"{int((y==0).sum())} low_risk")
    print(f"Features: {len(FEATURE_COLS)}")
    print(f"Folds: {N_FOLDS} (GroupKFold by show_id, manually stratified)\n")

    # Verify fold distribution
    print("Show → fold assignment:")
    for show, fold in sorted(SHOW_TO_FOLD.items(), key=lambda x: x[1]):
        show_mask = df[GROUP_COL] == show
        n = show_mask.sum()
        n_pos = y[show_mask.values].sum()
        print(f"  Fold {fold}: {show} ({n} eps, {n_pos} positive)")
    print()

    fold_models = []
    fold_shap_values = np.zeros((len(df), len(FEATURE_COLS)))
    oof_probs = np.zeros(len(df))
    fold_aucs = []

    # Use GroupKFold with precomputed fold assignments as groups
    # (each unique fold index = one group)
    gkf = GroupKFold(n_splits=N_FOLDS)

    for fold_idx, (train_idx, val_idx) in enumerate(
        gkf.split(X, y, groups=fold_assignments)
    ):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        n_pos_val = int(y_val.sum())
        n_pos_train = int(y_train.sum())
        print(f"Fold {fold_idx}: train={len(X_train)} ({n_pos_train} pos), "
              f"val={len(X_val)} ({n_pos_val} pos)")

        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        oof_probs[val_idx] = val_probs

        if n_pos_val >= 1 and n_pos_val < len(y_val):
            auc = roc_auc_score(y_val, val_probs)
            fold_aucs.append(auc)
            print(f"  AUC-ROC: {auc:.4f}")
        else:
            auc = None
            print(f"  AUC-ROC: N/A (fold has {n_pos_val} positives — "
                  f"reported in blended OOF only)")

        # SHAP values for this fold's validation set
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_val)
        fold_shap_values[val_idx] = shap_vals

        # Save fold model
        model_path = os.path.join(MODEL_DIR, f"xgb_fold_{fold_idx}.json")
        model.save_model(model_path)
        fold_models.append(model_path)

        print()

    # --- Blended OOF metrics (primary evaluation) ---
    oof_auc = roc_auc_score(y, oof_probs)
    print(f"--- Results ---")
    print(f"Per-fold AUC-ROC: {[round(a, 4) for a in fold_aucs]}")
    if fold_aucs:
        print(f"Mean ± Std:       {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
    print(f"Blended OOF AUC-ROC (primary): {oof_auc:.4f}")

    # --- Global SHAP importance ---
    mean_abs_shap = np.abs(fold_shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({
        "feature": FEATURE_COLS,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    print(f"\nTop 10 features by mean |SHAP|:")
    print(shap_importance.head(10).to_string(index=False))

    # --- Save outputs ---
    np.save(os.path.join(MODEL_DIR, "oof_probs.npy"), oof_probs)
    np.save(os.path.join(MODEL_DIR, "oof_shap_values.npy"), fold_shap_values)
    shap_importance.to_csv(os.path.join(MODEL_DIR, "shap_importance.csv"), index=False)

    # Save metadata for downstream use (evaluator, Streamlit)
    meta = {
        "feature_cols": FEATURE_COLS,
        "fold_model_paths": fold_models,
        "oof_auc": oof_auc,
        "per_fold_aucs": fold_aucs,
        "n_episodes": len(df),
        "n_high_risk": int(y.sum()),
        "show_to_fold": SHOW_TO_FOLD,
    }
    with open(os.path.join(MODEL_DIR, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved: {N_FOLDS} fold models, OOF probs, SHAP values, metadata")
    print(f"Model directory: {MODEL_DIR}/")


if __name__ == "__main__":
    main()