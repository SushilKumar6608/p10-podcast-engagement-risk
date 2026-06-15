"""
episode_selector.py
Layer 1: Data Acquisition

Selects 50 episodes from the RSS episode index according to a target
duration distribution, spread across shows for genre diversity.

Target duration buckets (of 50 episodes):
  - ~10 min  (5-15 min range)   : 35% -> ~18 episodes
  - ~20 min  (15-25 min range)  : 35% -> ~17 episodes
  - ~30 min  (25-35 min range)  : 20% -> ~10 episodes
  - 40-60 min                   : 10% -> ~5 episodes

Output: data/raw/metadata/selected_episodes.csv
"""

import pandas as pd
import numpy as np

INPUT_CSV = "data/raw/metadata/rss_episode_index.csv"
OUTPUT_CSV = "data/raw/metadata/selected_episodes.csv"

TOTAL_EPISODES = 150
RANDOM_SEED = 99  # different seed from first run (seed=42) to get fresh picks

# (label, min_minutes, max_minutes, target_count)
# Same proportions as original: 35% short, 35% medium, 20% long, 10% xlong
BUCKETS = [
    ("short_10min", 5, 15, 53),
    ("medium_20min", 15, 25, 52),
    ("long_30min", 25, 35, 30),
    ("xlong_40_60min", 35, 65, 15),
]

# Already-selected episodes to exclude from new picks
EXISTING_SELECTED_CSV = "data/raw/metadata/selected_episodes.csv"


def main():
    df = pd.read_csv(INPUT_CSV)

    # Drop rows with missing audio URL or duration
    before = len(df)
    df = df.dropna(subset=["audio_url", "duration_min"])
    print(f"Loaded {before} episodes, {len(df)} have valid audio_url + duration")

    rng = np.random.default_rng(RANDOM_SEED)
    selected_frames = []

    for label, lo, hi, target_n in BUCKETS:
        bucket_df = df[(df["duration_min"] >= lo) & (df["duration_min"] < hi)]
        n_available = len(bucket_df)
        n_pick = min(target_n, n_available)

        if n_pick < target_n:
            print(f"  WARNING: bucket '{label}' wanted {target_n} but only {n_available} available")

        # Spread picks across shows: sample proportionally, shuffled
        bucket_df = bucket_df.sample(frac=1.0, random_state=RANDOM_SEED)  # shuffle

        # Round-robin across shows to maximize diversity
        picks = []
        shows = bucket_df["show_id"].unique()
        rng.shuffle(shows)
        per_show_iters = {show: iter(bucket_df[bucket_df["show_id"] == show].to_dict("records"))
                           for show in shows}

        while len(picks) < n_pick:
            progressed = False
            for show in shows:
                if len(picks) >= n_pick:
                    break
                try:
                    picks.append(next(per_show_iters[show]))
                    progressed = True
                except StopIteration:
                    continue
            if not progressed:
                break

        bucket_selected = pd.DataFrame(picks)
        bucket_selected["duration_bucket"] = label
        selected_frames.append(bucket_selected)
        print(f"  Bucket '{label}': selected {len(bucket_selected)} episodes "
              f"(from {bucket_df['show_id'].nunique()} shows)")

    result = pd.concat(selected_frames, ignore_index=True)

    # Assign a simple episode_id for downstream use
    result = result.reset_index(drop=True)
    result["episode_id"] = ["ep_" + str(i).zfill(3) for i in range(len(result))]

    cols = ["episode_id", "show_id", "episode_title", "duration_min",
            "duration_bucket", "published", "audio_url"]
    result = result[cols]

    result.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(result)} selected episodes to {OUTPUT_CSV}")

    print("\nFinal show distribution:")
    print(result["show_id"].value_counts())

    print("\nFinal duration bucket distribution:")
    print(result["duration_bucket"].value_counts())


if __name__ == "__main__":
    main()