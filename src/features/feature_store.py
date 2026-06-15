"""
feature_store.py
Layer 3: Feature Extraction - Final Assembly

Combines text and audio per-step features for each episode, then computes:

PREDICTIVE FEATURES (given to XGBoost):
  Trajectory features (Option A) - velocity and acceleration of:
    - words_per_minute across 8 steps
    - rms_energy across 8 steps
    - pitch_mean across 8 steps
  Computed as:
    - mean, std of the raw per-step values
    - velocity: first-order diff (step[i+1] - step[i]), mean and std
    - acceleration: second-order diff, mean and std

  Acoustic-textual misalignment (Option B):
    - misalignment_ratio: mean(rms_energy_variance_per_step) /
      mean(lexical_entropy_per_step)
      High value = loud/variable delivery on low-complexity text (over-delivery)
      Low value  = flat/monotone delivery on high-complexity text (under-delivery)
      Both are engagement-risk signals.

LABEL-CONSTRUCTION SIGNALS (used ONLY to build the binary label, NOT given to XGBoost):
  - overall_silence_ratio (from audio_processor)
  - sentiment_variance (from text_processor)
  - topic_coherence (from text_processor; inverted: low coherence = high risk)

LABEL:
  A per-episode risk_index is computed as a weighted sum of the three
  label-construction signals (normalised to [0,1] within this cohort).
  Episodes in the top quartile of risk_index are labeled high_risk=1.

Output:
  data/features/episode_features.parquet  (one row per episode, all features + label)
  data/features/label_construction.csv    (risk_index and component signals, for audit)
"""

import os
import json
import numpy as np
import pandas as pd

MANIFEST_CSV = "data/manifest.csv"
TEXT_FEATURE_DIR = "data/features/text"
AUDIO_FEATURE_DIR = "data/features/audio"
OUTPUT_PARQUET = "data/features/episode_features.parquet"
OUTPUT_LABEL_AUDIT = "data/features/label_construction.csv"

# Weight of each label-construction component in the risk index.
# Silence is weighted highest (most direct proxy for dead content),
# topic drift second, sentiment flatness third.
LABEL_WEIGHTS = {
    "silence": 0.50,
    "topic_drift": 0.30,   # = 1 - topic_coherence (low coherence -> high drift)
    "sentiment_flat": 0.20, # = 1 - normalised(sentiment_variance) (low var -> flat)
}

HIGH_RISK_QUANTILE = 0.75  # top 25% -> high_risk=1


def compute_trajectory_features(values, prefix):
    """
    Given a list of per-step numeric values, compute:
      mean, std, velocity (1st diff) mean/std, acceleration (2nd diff) mean/std.
    Returns a dict with keys prefixed by `prefix`.
    """
    arr = np.array(values, dtype=float)
    feat = {}
    feat[f"{prefix}_mean"] = round(float(np.mean(arr)), 6)
    feat[f"{prefix}_std"] = round(float(np.std(arr)), 6)

    if len(arr) >= 2:
        vel = np.diff(arr)
        feat[f"{prefix}_vel_mean"] = round(float(np.mean(vel)), 6)
        feat[f"{prefix}_vel_std"] = round(float(np.std(vel)), 6)
    else:
        feat[f"{prefix}_vel_mean"] = 0.0
        feat[f"{prefix}_vel_std"] = 0.0

    if len(arr) >= 3:
        acc = np.diff(arr, n=2)
        feat[f"{prefix}_acc_mean"] = round(float(np.mean(acc)), 6)
        feat[f"{prefix}_acc_std"] = round(float(np.std(acc)), 6)
    else:
        feat[f"{prefix}_acc_mean"] = 0.0
        feat[f"{prefix}_acc_std"] = 0.0

    return feat


def compute_misalignment_ratio(audio_steps, text_steps):
    """
    Acoustic-textual misalignment ratio (Option B).

    Measures the mismatch between acoustic delivery variability and textual
    complexity. Both components are normalised to [0,1] within each episode
    before computing the ratio, to eliminate scale differences between
    RMS (small absolute values ~0.05-0.13) and lexical entropy (range ~2-4).

    normalised_rms_variance / (normalised_mean_entropy + epsilon)

    High ratio: high energy variance relative to low textual complexity
                (animated delivery on simple content)
    Low ratio:  low energy variance relative to high textual complexity
                (flat/monotone delivery on dense content) -> engagement risk
    """
    rms_values = np.array([s["rms_energy"] for s in audio_steps], dtype=float)
    entropy_values = np.array([s["lexical_entropy"] for s in text_steps], dtype=float)

    # Normalise RMS to [0,1] within this episode's steps
    rms_range = rms_values.max() - rms_values.min()
    if rms_range > 1e-8:
        rms_norm = (rms_values - rms_values.min()) / rms_range
    else:
        rms_norm = np.zeros_like(rms_values)

    # Normalise entropy to [0,1] within this episode's steps
    ent_range = entropy_values.max() - entropy_values.min()
    if ent_range > 1e-8:
        ent_norm = (entropy_values - entropy_values.min()) / ent_range
    else:
        ent_norm = np.zeros_like(entropy_values)

    rms_variance_norm = float(np.var(rms_norm))
    mean_entropy_norm = float(np.mean(ent_norm))

    epsilon = 1e-4  # prevents division by zero
    ratio = round(rms_variance_norm / (mean_entropy_norm + epsilon), 6)
    return ratio


def normalise_series(s):
    """Min-max normalise a pandas Series to [0, 1]. Returns 0.5 if all equal."""
    rng = s.max() - s.min()
    if rng < 1e-10:
        return pd.Series([0.5] * len(s), index=s.index)
    return (s - s.min()) / rng


def main():
    os.makedirs("data/features", exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)
    rows = []

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]

        with open(os.path.join(TEXT_FEATURE_DIR, f"{episode_id}.json"), "r") as f:
            text_feat = json.load(f)

        with open(os.path.join(AUDIO_FEATURE_DIR, f"{episode_id}.json"), "r") as f:
            audio_feat = json.load(f)

        text_steps = text_feat["per_step"]
        audio_steps = audio_feat["per_step"]

        # Align step count (use the minimum — edge case for very short episodes)
        n_steps = min(len(text_steps), len(audio_steps))
        text_steps = text_steps[:n_steps]
        audio_steps = audio_steps[:n_steps]

        # --- PREDICTIVE FEATURES ---

        wpm_vals = [s["words_per_minute"] for s in text_steps]
        rms_vals = [s["rms_energy"] for s in audio_steps]
        pitch_vals = [s["pitch_mean"] for s in audio_steps]

        feat = {"episode_id": episode_id, "show_id": row["show_id"],
                "duration_min": row["duration_min"],
                "duration_bucket": row["duration_bucket"]}

        feat.update(compute_trajectory_features(wpm_vals, "wpm"))
        feat.update(compute_trajectory_features(rms_vals, "rms"))
        feat.update(compute_trajectory_features(pitch_vals, "pitch"))

        feat["misalignment_ratio"] = compute_misalignment_ratio(audio_steps, text_steps)

        # --- LABEL-CONSTRUCTION SIGNALS (stored separately, not in XGBoost features) ---
        feat["_label_silence_ratio"] = audio_feat["overall_silence_ratio"]
        feat["_label_sentiment_variance"] = text_feat["sentiment_variance"]
        feat["_label_topic_coherence"] = text_feat["topic_coherence"]

        rows.append(feat)

    df = pd.DataFrame(rows)

    # --- BUILD RISK INDEX AND BINARY LABEL (within-show Z-score normalisation) ---
    # Label-construction signals are standardised within each show's episodes
    # before combining into a risk index. This strips out production-format
    # signatures (e.g. comedy shows naturally have more silence; storytelling
    # shows naturally have slower pacing) and isolates episodes that deviate
    # from their OWN show's baseline — a genuine content-quality signal.
    #
    # Shows with fewer than MIN_EPISODES_FOR_ZSCORE episodes fall back to
    # global percentile ranking for that signal (Z-score from <4 samples is
    # unreliable). See findings.md Entry 5.

    MIN_EPISODES_FOR_ZSCORE = 4

    def within_show_zscore(series, show_ids):
        """Z-score each value relative to its show's mean and std."""
        result = series.copy().astype(float)
        for show in show_ids.unique():
            mask = show_ids == show
            vals = series[mask]
            if mask.sum() >= MIN_EPISODES_FOR_ZSCORE:
                mu = vals.mean()
                sigma = vals.std()
                if sigma > 1e-8:
                    result[mask] = (vals - mu) / sigma
                else:
                    result[mask] = 0.0  # all identical within show -> no deviation
            else:
                # Fallback: global percentile rank for this show's episodes
                global_rank = series.rank(pct=True)
                result[mask] = global_rank[mask]
        return result

    # Z-score each label-construction signal within show
    silence_z = within_show_zscore(df["_label_silence_ratio"], df["show_id"])
    # Topic drift: invert coherence (low coherence = high drift = high risk)
    topic_drift_z = within_show_zscore(1 - df["_label_topic_coherence"], df["show_id"])
    # Sentiment: invert variance (low variance = flat = high risk)
    sentiment_flat_z = within_show_zscore(1 - df["_label_sentiment_variance"], df["show_id"])

    # Clip Z-scores to [-3, 3] to prevent extreme outliers from dominating
    silence_z = silence_z.clip(-3, 3)
    topic_drift_z = topic_drift_z.clip(-3, 3)
    sentiment_flat_z = sentiment_flat_z.clip(-3, 3)

    # Normalise clipped Z-scores to [0, 1] for weighted combination
    silence_norm = normalise_series(silence_z)
    topic_drift_norm = normalise_series(topic_drift_z)
    sentiment_flat_norm = normalise_series(sentiment_flat_z)

    df["risk_index"] = (
        LABEL_WEIGHTS["silence"] * silence_norm +
        LABEL_WEIGHTS["topic_drift"] * topic_drift_norm +
        LABEL_WEIGHTS["sentiment_flat"] * sentiment_flat_norm
    )

    threshold = df["risk_index"].quantile(HIGH_RISK_QUANTILE)
    df["high_risk"] = (df["risk_index"] >= threshold).astype(int)

    # --- SAVE LABEL AUDIT (includes label-construction signals + risk_index + label) ---
    label_cols = ["episode_id", "show_id", "duration_bucket",
                  "_label_silence_ratio", "_label_sentiment_variance",
                  "_label_topic_coherence", "risk_index", "high_risk"]
    df[label_cols].to_csv(OUTPUT_LABEL_AUDIT, index=False)

    # --- SAVE PREDICTIVE FEATURE TABLE (drop label-construction signals) ---
    drop_cols = ["_label_silence_ratio", "_label_sentiment_variance", "_label_topic_coherence"]
    feature_df = df.drop(columns=drop_cols)
    feature_df.to_parquet(OUTPUT_PARQUET, index=False)

    print(f"Wrote {len(feature_df)} episodes to {OUTPUT_PARQUET}")
    print(f"Label audit written to {OUTPUT_LABEL_AUDIT}")
    print(f"\nLabel distribution:")
    print(df["high_risk"].value_counts())
    print(f"\nRisk index threshold (top {int((1-HIGH_RISK_QUANTILE)*100)}%): {threshold:.4f}")
    print(f"\nTop 5 highest-risk episodes:")
    print(df[["episode_id", "show_id", "risk_index", "high_risk"]].sort_values(
        "risk_index", ascending=False).head())
    print(f"\nBottom 5 lowest-risk episodes:")
    print(df[["episode_id", "show_id", "risk_index", "high_risk"]].sort_values(
        "risk_index", ascending=False).tail())


if __name__ == "__main__":
    main()