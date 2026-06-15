"""
verify_layer1.py
Layer 1: Data Acquisition - Verification

Checks that:
  - Every row in manifest.csv has a corresponding audio file on disk
  - Each audio file is readable and its actual duration roughly matches
    the duration_min reported by the RSS feed (sanity check against
    corrupt/truncated downloads)

Writes results back into manifest.csv as new columns:
  - actual_duration_min
  - duration_diff_min
  - audio_ok (bool)
"""

import os
import pandas as pd
import librosa

MANIFEST_CSV = "data/manifest.csv"
AUDIO_DIR = "data/raw/audio"

# If actual duration differs from reported duration by more than this
# many minutes, flag it for review.
TOLERANCE_MIN = 2.0

# (label, min_minutes, max_minutes) - same boundaries as episode_selector.py,
# used here to recompute duration_bucket from the verified actual duration.
BUCKET_BOUNDARIES = [
    ("short_10min", 5, 15),
    ("medium_20min", 15, 25),
    ("long_30min", 25, 35),
    ("xlong_40_60min", 35, 65),
]


def bucket_for_duration(actual_min):
    for label, lo, hi in BUCKET_BOUNDARIES:
        if lo <= actual_min < hi:
            return label
    if actual_min < BUCKET_BOUNDARIES[0][1]:
        return BUCKET_BOUNDARIES[0][0]
    return BUCKET_BOUNDARIES[-1][0]


def main():
    manifest = pd.read_csv(MANIFEST_CSV)

    actual_durations = []
    diffs = []
    ok_flags = []

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        audio_path = os.path.join(AUDIO_DIR, f"{episode_id}.mp3")

        if not os.path.exists(audio_path):
            print(f"[{idx+1}/{len(manifest)}] {episode_id}: MISSING FILE")
            actual_durations.append(None)
            diffs.append(None)
            ok_flags.append(False)
            continue

        try:
            # sr=None keeps native sample rate; we only need duration
            duration_sec = librosa.get_duration(path=audio_path)
            actual_min = round(duration_sec / 60, 2)
            reported_min = row["duration_min"]
            diff = round(actual_min - reported_min, 2)

            ok = abs(diff) <= TOLERANCE_MIN
            status = "OK" if ok else "MISMATCH"

            print(f"[{idx+1}/{len(manifest)}] {episode_id}: "
                  f"reported={reported_min} min, actual={actual_min} min, "
                  f"diff={diff} -> {status}")

            actual_durations.append(actual_min)
            diffs.append(diff)
            ok_flags.append(ok)

        except Exception as e:
            print(f"[{idx+1}/{len(manifest)}] {episode_id}: ERROR reading file - {e}")
            actual_durations.append(None)
            diffs.append(None)
            ok_flags.append(False)

    manifest["actual_duration_min"] = actual_durations
    manifest["duration_diff_min"] = diffs
    manifest["audio_ok"] = ok_flags

    # Preserve the originally feed-reported duration for reference, then
    # promote the verified librosa duration to be canonical going forward.
    manifest["reported_duration_min"] = manifest["duration_min"]
    manifest["duration_min"] = manifest["actual_duration_min"]
    manifest["duration_bucket"] = manifest["actual_duration_min"].apply(
        lambda m: bucket_for_duration(m) if pd.notna(m) else None
    )

    manifest.to_csv(MANIFEST_CSV, index=False)

    n_ok = sum(ok_flags)
    n_total = len(manifest)
    print(f"\n--- Verification summary ---")
    print(f"OK:        {n_ok}/{n_total}")
    print(f"Flagged:   {n_total - n_ok}/{n_total}")

    if n_ok < n_total:
        print("\nFlagged episodes (metadata duration mismatch, files are valid):")
        print(manifest[~manifest["audio_ok"]][
            ["episode_id", "show_id", "reported_duration_min", "actual_duration_min", "duration_diff_min"]
        ])

    print("\nUpdated duration_bucket distribution (based on verified audio length):")
    print(manifest["duration_bucket"].value_counts())


if __name__ == "__main__":
    main()