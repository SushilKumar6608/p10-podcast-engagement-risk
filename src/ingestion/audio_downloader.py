"""
audio_downloader.py
Layer 1: Data Acquisition

Downloads audio files for all episodes in selected_episodes.csv into
data/raw/audio/{episode_id}.mp3, and builds/updates manifest.csv which
tracks processing status for every downstream layer.

Resumable: if interrupted, re-running this script will skip episodes
that were already downloaded successfully.
"""

import os
import time
import pandas as pd
import requests

SELECTED_CSV = "data/raw/metadata/selected_episodes.csv"
AUDIO_DIR = "data/raw/audio"
MANIFEST_CSV = "data/manifest.csv"

REQUEST_TIMEOUT = 60  # seconds
CHUNK_SIZE = 1024 * 256  # 256 KB


def load_or_init_manifest(selected_df):
    """Load existing manifest if present, otherwise create from selected_episodes."""
    if os.path.exists(MANIFEST_CSV):
        manifest = pd.read_csv(MANIFEST_CSV)
        print(f"Loaded existing manifest with {len(manifest)} rows")
    else:
        manifest = selected_df[[
            "episode_id", "show_id", "episode_title",
            "duration_min", "duration_bucket"
        ]].copy()
        manifest["audio_path"] = ""
        manifest["transcript_path"] = ""
        manifest["features_path"] = ""
        manifest["status"] = "pending"
        print(f"Initialized new manifest with {len(manifest)} rows")
    return manifest


def download_episode(episode_id, audio_url, dest_path):
    """Download a single audio file with streaming, return True on success."""
    try:
        with requests.get(audio_url, stream=True, timeout=REQUEST_TIMEOUT,
                           headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as e:
        print(f"    ERROR downloading {episode_id}: {e}")
        # Clean up partial file
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)

    selected_df = pd.read_csv(SELECTED_CSV)
    manifest = load_or_init_manifest(selected_df)

    # Merge in audio_url for download (not stored long-term in manifest)
    url_map = dict(zip(selected_df["episode_id"], selected_df["audio_url"]))

    total = len(manifest)
    downloaded_now = 0
    already_done = 0
    failed = 0

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        dest_path = os.path.join(AUDIO_DIR, f"{episode_id}.mp3")

        if row.get("status") == "downloaded" and os.path.exists(dest_path):
            already_done += 1
            continue

        audio_url = url_map.get(episode_id)
        if not audio_url:
            print(f"[{idx+1}/{total}] {episode_id}: no audio_url found, skipping")
            manifest.at[idx, "status"] = "no_url"
            failed += 1
            continue

        print(f"[{idx+1}/{total}] Downloading {episode_id} "
              f"({row['show_id']}, {row['duration_min']} min)...")

        start = time.time()
        success = download_episode(episode_id, audio_url, dest_path)
        elapsed = time.time() - start

        if success:
            size_mb = os.path.getsize(dest_path) / (1024 * 1024)
            print(f"    OK: {size_mb:.1f} MB in {elapsed:.1f}s")
            manifest.at[idx, "audio_path"] = dest_path
            manifest.at[idx, "status"] = "downloaded"
            downloaded_now += 1
        else:
            manifest.at[idx, "status"] = "download_failed"
            failed += 1

        # Save manifest after every episode so progress persists if interrupted
        manifest.to_csv(MANIFEST_CSV, index=False)

    print("\n--- Download summary ---")
    print(f"Already done (skipped): {already_done}")
    print(f"Downloaded this run:    {downloaded_now}")
    print(f"Failed:                 {failed}")
    print(f"Total:                  {total}")
    print(f"\nManifest saved to {MANIFEST_CSV}")


if __name__ == "__main__":
    main()