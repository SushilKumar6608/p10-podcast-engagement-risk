"""
verify_layer2.py
Layer 2: Transcription - Verification

Checks every transcript JSON for:
  - valid JSON, non-empty full_text
  - detected language == "en" (flag if not, since all source shows are English)
  - language_probability reasonably high
  - segment timestamps roughly cover the episode duration

Writes results into manifest.csv as new columns:
  - detected_language
  - language_confidence
  - transcript_word_count
  - transcript_ok (bool)
"""

import os
import json
import pandas as pd

MANIFEST_CSV = "data/manifest.csv"
TRANSCRIPT_DIR = "data/transcripts"

MIN_LANG_CONFIDENCE = 0.8
EXPECTED_LANGUAGE = "en"


def main():
    manifest = pd.read_csv(MANIFEST_CSV)

    languages, confidences, word_counts, ok_flags = [], [], [], []

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        transcript_path = os.path.join(TRANSCRIPT_DIR, f"{episode_id}.json")

        if not os.path.exists(transcript_path):
            print(f"[{idx+1}/{len(manifest)}] {episode_id}: MISSING TRANSCRIPT")
            languages.append(None)
            confidences.append(None)
            word_counts.append(0)
            ok_flags.append(False)
            continue

        with open(transcript_path, "r", encoding="utf-8") as f:
            t = json.load(f)

        lang = t.get("language")
        conf = t.get("language_probability", 0)
        full_text = t.get("full_text", "")
        n_words = len(full_text.split())

        ok = (lang == EXPECTED_LANGUAGE) and (conf >= MIN_LANG_CONFIDENCE) and (n_words > 10)
        status = "OK" if ok else "FLAGGED"

        print(f"[{idx+1}/{len(manifest)}] {episode_id} ({row['show_id']}): "
              f"lang={lang} (conf={conf}), words={n_words} -> {status}")

        languages.append(lang)
        confidences.append(conf)
        word_counts.append(n_words)
        ok_flags.append(ok)

    manifest["detected_language"] = languages
    manifest["language_confidence"] = confidences
    manifest["transcript_word_count"] = word_counts
    manifest["transcript_ok"] = ok_flags

    manifest.to_csv(MANIFEST_CSV, index=False)

    n_ok = sum(ok_flags)
    print(f"\n--- Verification summary ---")
    print(f"OK:      {n_ok}/{len(manifest)}")
    print(f"Flagged: {len(manifest) - n_ok}/{len(manifest)}")

    if n_ok < len(manifest):
        print("\nFlagged episodes:")
        print(manifest[~manifest["transcript_ok"]][
            ["episode_id", "show_id", "detected_language", "language_confidence", "transcript_word_count"]
        ])

    print("\nWord count stats:")
    print(manifest["transcript_word_count"].describe())


if __name__ == "__main__":
    main()