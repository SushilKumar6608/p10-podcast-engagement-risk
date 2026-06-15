"""
verify_layer3.py
Layer 3: Feature Store - Verification

Checks the assembled feature parquet for:
  - correct row count (50 episodes)
  - no NaN values in any predictive feature column
  - no infinite values
  - label distribution (13 high_risk=1, 37 high_risk=0)
  - feature value ranges make sense (no negative RMS, no zero-only columns)
  - misalignment_ratio is finite and non-negative for all rows
"""

import pandas as pd
import numpy as np

PARQUET_PATH = "data/features/episode_features.parquet"
LABEL_AUDIT_PATH = "data/features/label_construction.csv"


def main():
    df = pd.read_parquet(PARQUET_PATH)
    audit = pd.read_csv(LABEL_AUDIT_PATH)

    print(f"Rows: {len(df)} (expected 50)")
    print(f"Columns: {len(df.columns)}")
    print(f"\nAll columns:\n{list(df.columns)}\n")

    # NaN check
    nan_counts = df.isnull().sum()
    nan_cols = nan_counts[nan_counts > 0]
    if len(nan_cols) == 0:
        print("NaN check: PASS (no NaN values)")
    else:
        print(f"NaN check: FAIL\n{nan_cols}")

    # Infinite value check (numeric columns only)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_mask = np.isinf(df[numeric_cols].values)
    if not inf_mask.any():
        print("Inf check:  PASS (no infinite values)")
    else:
        inf_cols = numeric_cols[inf_mask.any(axis=0)]
        print(f"Inf check:  FAIL - infinite values in: {list(inf_cols)}")

    # Label distribution
    dist = df["high_risk"].value_counts()
    print(f"\nLabel distribution:\n{dist}")
    if dist.get(1, 0) == 13 and dist.get(0, 0) == 37:
        print("Label distribution: PASS (13 high_risk, 37 low_risk)")
    else:
        print("Label distribution: unexpected — check quantile logic")

    # RMS sanity: raw RMS mean and std must be non-negative (velocity/acceleration can be negative by design)
    rms_raw_cols = [c for c in df.columns if c in ["rms_mean", "rms_std"]]
    rms_neg = (df[rms_raw_cols] < 0).any().any()
    print(f"\nRMS non-negative check (raw rms_mean, rms_std only): {'FAIL' if rms_neg else 'PASS'}")

    # Misalignment ratio: finite and non-negative
    mis = df["misalignment_ratio"]
    ok = (mis >= 0).all() and np.isfinite(mis).all()
    print(f"Misalignment ratio check: {'PASS' if ok else 'FAIL'}")
    print(f"  min={mis.min():.6f}, max={mis.max():.6f}, mean={mis.mean():.6f}")

    # Zero-column check (any column all zeros = likely a bug)
    zero_cols = [c for c in numeric_cols if df[c].std() == 0]
    if zero_cols:
        print(f"\nZero-variance columns (possible bug): {zero_cols}")
    else:
        print("\nZero-variance check: PASS (all numeric columns have variance)")

    # Feature summary
    predictive_cols = [c for c in numeric_cols
                       if c not in ["high_risk", "duration_min", "risk_index"]]
    print(f"\nPredictive feature summary ({len(predictive_cols)} features):")
    print(df[predictive_cols].describe().round(4))


if __name__ == "__main__":
    main()