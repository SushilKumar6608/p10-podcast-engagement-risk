"""
test_pipeline_flow.py
Integration Tests: End-to-End Pipeline Trace

Verifies that the full pipeline from manifest → transcripts → features →
model prediction produces consistent, valid outputs end-to-end.

Does NOT re-run any processing — reads existing artifacts and checks
they are mutually consistent across all layers.
"""

import os
import json
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

MANIFEST_CSV = "data/manifest.csv"
TRANSCRIPT_DIR = "data/transcripts"
TEXT_FEATURE_DIR = "data/features/text"
AUDIO_FEATURE_DIR = "data/features/audio"
PARQUET_PATH = "data/features/episode_features.parquet"
LABEL_AUDIT_PATH = "data/features/label_construction.csv"
MODEL_DIR = "data/models"
META_PATH = "data/models/training_meta.json"
OOF_PROBS_PATH = "data/models/oof_probs.npy"
EVAL_PREDICTIONS_PATH = "data/models/evaluation/episode_predictions.csv"


class TestPipelineFlow:

    @pytest.fixture(scope="class")
    def manifest(self):
        return pd.read_csv(MANIFEST_CSV)

    @pytest.fixture(scope="class")
    def features(self):
        return pd.read_parquet(PARQUET_PATH)

    @pytest.fixture(scope="class")
    def meta(self):
        with open(META_PATH) as f:
            return json.load(f)

    def test_manifest_covers_all_episodes(self, manifest):
        assert len(manifest) == 150, f"Manifest has {len(manifest)} rows, expected 150"

    def test_all_manifest_episodes_have_transcripts(self, manifest):
        missing = []
        for ep_id in manifest["episode_id"]:
            if not os.path.exists(os.path.join(TRANSCRIPT_DIR, f"{ep_id}.json")):
                missing.append(ep_id)
        assert len(missing) == 0, f"Missing transcripts for: {missing}"

    def test_all_manifest_episodes_have_text_features(self, manifest):
        missing = []
        for ep_id in manifest["episode_id"]:
            if not os.path.exists(os.path.join(TEXT_FEATURE_DIR, f"{ep_id}.json")):
                missing.append(ep_id)
        assert len(missing) == 0, f"Missing text features for: {missing}"

    def test_all_manifest_episodes_have_audio_features(self, manifest):
        missing = []
        for ep_id in manifest["episode_id"]:
            if not os.path.exists(os.path.join(AUDIO_FEATURE_DIR, f"{ep_id}.json")):
                missing.append(ep_id)
        assert len(missing) == 0, f"Missing audio features for: {missing}"

    def test_feature_parquet_covers_all_episodes(self, manifest, features):
        manifest_ids = set(manifest["episode_id"])
        feature_ids = set(features["episode_id"])
        missing = manifest_ids - feature_ids
        assert len(missing) == 0, f"Episodes in manifest but not in features: {missing}"

    def test_transcript_and_text_feature_episode_ids_align(self, manifest):
        """Every transcript must have a corresponding text feature file with matching episode_id."""
        for ep_id in manifest["episode_id"]:
            t_path = os.path.join(TRANSCRIPT_DIR, f"{ep_id}.json")
            f_path = os.path.join(TEXT_FEATURE_DIR, f"{ep_id}.json")
            with open(t_path) as f:
                t = json.load(f)
            with open(f_path) as f:
                feat = json.load(f)
            assert feat.get("episode_id") == ep_id, \
                f"episode_id mismatch in text feature: expected {ep_id}, got {feat.get('episode_id')}"

    def test_oof_predictions_cover_all_episodes(self, features):
        oof_probs = np.load(OOF_PROBS_PATH)
        assert len(oof_probs) == len(features), \
            f"OOF probs length {len(oof_probs)} != features length {len(features)}"

    def test_oof_probabilities_bounded(self):
        oof_probs = np.load(OOF_PROBS_PATH)
        assert np.all(oof_probs >= 0) and np.all(oof_probs <= 1), \
            f"OOF probs outside [0,1]: min={oof_probs.min():.4f}, max={oof_probs.max():.4f}"

    def test_fold_models_all_exist(self, meta):
        for path in meta["fold_model_paths"]:
            assert os.path.exists(path), f"Fold model not found: {path}"

    def test_fold_models_produce_valid_predictions(self, features, meta):
        """Load each fold model and confirm it produces valid probability outputs."""
        X = features[meta["feature_cols"]].values
        for path in meta["fold_model_paths"]:
            model = xgb.XGBClassifier()
            model.load_model(path)
            probs = model.predict_proba(X)[:, 1]
            assert probs.shape == (len(X),), f"{path}: unexpected output shape {probs.shape}"
            assert np.all(probs >= 0) and np.all(probs <= 1), \
                f"{path}: probabilities outside [0,1]"

    def test_episode_predictions_file_exists_and_complete(self, features):
        assert os.path.exists(EVAL_PREDICTIONS_PATH), \
            f"Episode predictions file not found: {EVAL_PREDICTIONS_PATH}"
        preds = pd.read_csv(EVAL_PREDICTIONS_PATH)
        assert len(preds) == len(features), \
            f"Predictions file has {len(preds)} rows, expected {len(features)}"
        assert "oof_prob" in preds.columns, "Missing oof_prob column in predictions"
        assert "predicted_label" in preds.columns, "Missing predicted_label column"

    def test_show_id_coverage_consistent_across_layers(self, manifest, features):
        manifest_shows = set(manifest["show_id"].unique())
        feature_shows = set(features["show_id"].unique())
        assert manifest_shows == feature_shows, \
            f"Show coverage mismatch: manifest={manifest_shows}, features={feature_shows}"