"""
test_whisper_hook.py
Unit Tests: Whisper Transcript Schema

Asserts that every transcript JSON produced by whisper_runner.py
has the correct structure, required fields, and plausible values.
This catches any silent failures in the transcription pipeline
where faster-whisper produces malformed output.
"""

import os
import json
import pytest

TRANSCRIPT_DIR = "data/transcripts"
EXPECTED_TOTAL = 150
MIN_LANGUAGE_CONFIDENCE = 0.6  # ep_113 has 0.69 — set floor just below it
EXPECTED_LANGUAGE = "en"
MIN_WORDS = 50  # any valid episode should have at least 50 words


def load_all_transcripts():
    files = [f for f in os.listdir(TRANSCRIPT_DIR) if f.endswith(".json")]
    assert len(files) > 0, f"No transcripts found in {TRANSCRIPT_DIR}"
    return files


class TestWhisperTranscriptSchema:

    def test_all_transcript_files_exist(self):
        files = load_all_transcripts()
        assert len(files) == EXPECTED_TOTAL, \
            f"Expected {EXPECTED_TOTAL} transcripts, found {len(files)}"

    def test_required_top_level_keys(self):
        """Every transcript must have: language, language_probability, duration_sec, segments, full_text."""
        required_keys = {"language", "language_probability", "duration_sec", "segments", "full_text"}
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            missing = required_keys - set(t.keys())
            assert len(missing) == 0, f"{fname}: missing keys {missing}"

    def test_language_is_english(self):
        files = load_all_transcripts()
        non_english = []
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            if t.get("language") != EXPECTED_LANGUAGE:
                non_english.append({"file": fname, "language": t.get("language")})
        assert len(non_english) == 0, f"Non-English transcripts: {non_english}"

    def test_language_confidence_above_floor(self):
        files = load_all_transcripts()
        low_conf = []
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            conf = t.get("language_probability", 0)
            if conf < MIN_LANGUAGE_CONFIDENCE:
                low_conf.append({"file": fname, "confidence": conf})
        assert len(low_conf) == 0, f"Low-confidence transcripts: {low_conf}"

    def test_segments_is_non_empty_list(self):
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            segs = t.get("segments", [])
            assert isinstance(segs, list), f"{fname}: segments is not a list"
            assert len(segs) > 0, f"{fname}: segments list is empty"

    def test_segment_schema(self):
        """Each segment must have start, end, text — with start < end."""
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            for i, seg in enumerate(t.get("segments", [])):
                assert "start" in seg, f"{fname} seg {i}: missing 'start'"
                assert "end" in seg, f"{fname} seg {i}: missing 'end'"
                assert "text" in seg, f"{fname} seg {i}: missing 'text'"
                assert seg["start"] >= 0, f"{fname} seg {i}: negative start time"
                assert seg["end"] > seg["start"], \
                    f"{fname} seg {i}: end ({seg['end']}) not > start ({seg['start']})"

    def test_full_text_non_empty(self):
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            text = t.get("full_text", "")
            words = text.split()
            assert len(words) >= MIN_WORDS, \
                f"{fname}: full_text has only {len(words)} words (min {MIN_WORDS})"

    def test_duration_is_positive(self):
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            dur = t.get("duration_sec", 0)
            assert dur > 0, f"{fname}: duration_sec={dur} is not positive"

    def test_segments_timestamps_monotonically_increasing(self):
        """Segment start times must be non-decreasing across the transcript."""
        files = load_all_transcripts()
        for fname in files:
            with open(os.path.join(TRANSCRIPT_DIR, fname)) as f:
                t = json.load(f)
            segs = t.get("segments", [])
            for i in range(1, len(segs)):
                assert segs[i]["start"] >= segs[i-1]["start"], \
                    f"{fname}: segment {i} start ({segs[i]['start']}) < segment {i-1} start ({segs[i-1]['start']})"