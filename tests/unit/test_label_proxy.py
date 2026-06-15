"""
test_label_proxy.py
Unit Tests: Label Proxy Logical Consistency

Asserts that the synthetic engagement-risk label produced by feature_store.py
satisfies its documented invariants:
  - Exactly 25% of episodes are labeled high_risk=1 (top-quartile definition)
  - Label is binary (only 0 and 1 values)
  - Risk index is in [0, 1] for all episodes
  - Every show has at least one high_risk=1 episode (Z-score standardisation
    should ensure within-show deviation is detectable for all shows)
  - Label-construction signals are present and non-null in the audit file
"""

import os
import pandas as pd
import pytest

LABEL_AUDIT_PATH = "data/features/label_construction.csv"
PARQUET_PATH = "data/features/episode_features.parquet"
EXPECTED_TOTAL = 150
HIGH_RISK_QUANTILE = 0.25  # top 25%
TOLERANCE = 2  # allow ±2 episodes from exact quartile due to ties at threshold


class TestLabelProxy:

    @pytest.fixture(scope="class")
    def audit(self):
        assert os.path.exists(LABEL_AUDIT_PATH), f"Label audit not found: {LABEL_AUDIT_PATH}"
        return pd.read_csv(LABEL_AUDIT_PATH)

    @pytest.fixture(scope="class")
    def features(self):
        assert os.path.exists(PARQUET_PATH), f"Feature parquet not found: {PARQUET_PATH}"
        return pd.read_parquet(PARQUET_PATH)

    def test_correct_episode_count(self, audit):
        assert len(audit) == EXPECTED_TOTAL, \
            f"Expected {EXPECTED_TOTAL} episodes in audit, found {len(audit)}"

    def test_label_is_binary(self, audit):
        unique_vals = set(audit["high_risk"].unique())
        assert unique_vals.issubset({0, 1}), \
            f"high_risk contains non-binary values: {unique_vals}"

    def test_high_risk_count_near_quartile(self, audit):
        n_high = audit["high_risk"].sum()
        expected = int(EXPECTED_TOTAL * HIGH_RISK_QUANTILE)
        assert abs(n_high - expected) <= TOLERANCE, \
            f"high_risk count {n_high} deviates from expected ~{expected} by more than {TOLERANCE}"

    def test_risk_index_bounded(self, audit):
        assert audit["risk_index"].between(0, 1).all(), \
            f"risk_index has values outside [0,1]: min={audit['risk_index'].min():.4f}, max={audit['risk_index'].max():.4f}"

    def test_every_show_has_at_least_one_positive(self, audit):
        """Z-score standardisation should produce at least one high_risk=1 per show."""
        show_pos = audit.groupby("show_id")["high_risk"].sum()
        zero_shows = show_pos[show_pos == 0].index.tolist()
        assert len(zero_shows) == 0, \
            f"Shows with zero positives (Z-score failed): {zero_shows}"

    def test_label_construction_signals_non_null(self, audit):
        signal_cols = ["_label_silence_ratio", "_label_sentiment_variance", "_label_topic_coherence"]
        for col in signal_cols:
            assert col in audit.columns, f"Missing column: {col}"
            null_count = audit[col].isnull().sum()
            assert null_count == 0, f"{col} has {null_count} null values"

    def test_silence_ratio_bounded(self, audit):
        col = "_label_silence_ratio"
        assert audit[col].between(0, 1).all(), \
            f"silence_ratio out of [0,1]: min={audit[col].min()}, max={audit[col].max()}"

    def test_topic_coherence_bounded(self, audit):
        col = "_label_topic_coherence"
        assert audit[col].between(0, 1).all(), \
            f"topic_coherence out of [0,1]: min={audit[col].min()}, max={audit[col].max()}"

    def test_label_consistent_between_audit_and_parquet(self, audit, features):
        """Labels in audit CSV and feature parquet must be identical."""
        merged = audit[["episode_id", "high_risk"]].merge(
            features[["episode_id", "high_risk"]],
            on="episode_id", suffixes=("_audit", "_parquet")
        )
        mismatches = merged[merged["high_risk_audit"] != merged["high_risk_parquet"]]
        assert len(mismatches) == 0, \
            f"Label mismatch between audit and parquet for {len(mismatches)} episodes"