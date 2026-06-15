"""
test_leakage_guard.py
Unit Tests: Feature Leakage Guard

Asserts that no per-step feature data in any text or audio feature JSON
extends past the 8-minute gating wall (or the episode-specific cap for
short episodes). This is the most critical architectural invariant in the
pipeline — any lookahead past the gating window would invalidate the
engagement-risk framing entirely.
"""

import os
import json
import pytest

TEXT_FEATURE_DIR = "data/features/text"
AUDIO_FEATURE_DIR = "data/features/audio"
GATING_WALL_MIN = 8.0


def load_all_feature_files(directory):
    files = [f for f in os.listdir(directory) if f.endswith(".json")]
    assert len(files) > 0, f"No feature files found in {directory}"
    return files


class TestTextLeakageGuard:

    def test_all_text_feature_files_exist(self):
        files = load_all_feature_files(TEXT_FEATURE_DIR)
        assert len(files) == 150, f"Expected 150 text feature files, found {len(files)}"

    def test_no_step_exceeds_gating_wall(self):
        files = load_all_feature_files(TEXT_FEATURE_DIR)
        violations = []
        for fname in files:
            with open(os.path.join(TEXT_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            wall = feat.get("gating_window_min", GATING_WALL_MIN)
            for step in feat.get("per_step", []):
                if step["end_min"] > wall + 0.01:  # 0.01 min tolerance for float rounding
                    violations.append({
                        "file": fname,
                        "step_index": step["step_index"],
                        "end_min": step["end_min"],
                        "wall": wall
                    })
        assert len(violations) == 0, f"Leakage detected in {len(violations)} steps: {violations[:3]}"

    def test_gating_window_never_exceeds_8_minutes(self):
        files = load_all_feature_files(TEXT_FEATURE_DIR)
        violations = []
        for fname in files:
            with open(os.path.join(TEXT_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            if feat.get("gating_window_min", 0) > GATING_WALL_MIN + 0.01:
                violations.append({"file": fname, "gating_window_min": feat["gating_window_min"]})
        assert len(violations) == 0, f"Gating window exceeds 8 min in: {violations}"

    def test_step_start_times_are_monotonically_increasing(self):
        files = load_all_feature_files(TEXT_FEATURE_DIR)
        for fname in files:
            with open(os.path.join(TEXT_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            steps = feat.get("per_step", [])
            for i in range(1, len(steps)):
                assert steps[i]["start_min"] >= steps[i-1]["start_min"], \
                    f"{fname}: step {i} start_min not monotonically increasing"


class TestAudioLeakageGuard:

    def test_all_audio_feature_files_exist(self):
        files = load_all_feature_files(AUDIO_FEATURE_DIR)
        assert len(files) == 150, f"Expected 150 audio feature files, found {len(files)}"

    def test_no_step_exceeds_gating_wall(self):
        files = load_all_feature_files(AUDIO_FEATURE_DIR)
        violations = []
        for fname in files:
            with open(os.path.join(AUDIO_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            wall = feat.get("gating_window_min", GATING_WALL_MIN)
            for step in feat.get("per_step", []):
                if step["end_min"] > wall + 0.01:
                    violations.append({
                        "file": fname,
                        "step_index": step["step_index"],
                        "end_min": step["end_min"],
                        "wall": wall
                    })
        assert len(violations) == 0, f"Audio leakage in {len(violations)} steps: {violations[:3]}"

    def test_silence_ratio_bounded(self):
        """Silence ratio must be in [0, 1] for all steps."""
        files = load_all_feature_files(AUDIO_FEATURE_DIR)
        for fname in files:
            with open(os.path.join(AUDIO_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            for step in feat.get("per_step", []):
                sr = step.get("silence_ratio", 0)
                assert 0.0 <= sr <= 1.0, \
                    f"{fname} step {step['step_index']}: silence_ratio={sr} out of [0,1]"

    def test_rms_energy_non_negative(self):
        """RMS energy must be non-negative for all steps."""
        files = load_all_feature_files(AUDIO_FEATURE_DIR)
        for fname in files:
            with open(os.path.join(AUDIO_FEATURE_DIR, fname)) as f:
                feat = json.load(f)
            for step in feat.get("per_step", []):
                rms = step.get("rms_energy", 0)
                assert rms >= 0, \
                    f"{fname} step {step['step_index']}: rms_energy={rms} is negative"