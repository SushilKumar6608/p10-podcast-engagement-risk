"""
rss_fetcher.py
Layer 1: Data Acquisition

Fetches episode metadata (title, audio URL, duration, published date)
from a list of podcast RSS feeds, and writes a combined CSV for review.

This is a DISCOVERY script: it does not download audio. It only lists
what's available so we can pick 50 episodes with the desired duration mix.
"""

import feedparser
import pandas as pd

# Feed URLs to try. If a feed fails or returns nothing, we'll fix/replace it.
FEEDS = {
    "the_moth": "https://feeds.feedburner.com/themothpodcast",
    "npr_politics": "https://feeds.npr.org/510310/podcast.xml",
    "ten_percent_happier": "https://rss.art19.com/ten-percent-happier",
    "welcome_to_night_vale": "https://feeds.feedburner.com/welcometonightvale",
    "stuff_you_should_know": "https://feeds.megaphone.fm/stuffyoushouldknow",
    "the_daily": "https://feeds.simplecast.com/54nAGcIl",
    "darknet_diaries": "https://feeds.megaphone.fm/darknetdiaries",
    "my_brother_my_brother_and_me": "https://feeds.simplecast.com/wjQvYtdl",
    "ted_talks_daily": "https://feeds.megaphone.fm/ted-talks-daily",
    "lore": "https://feeds.megaphone.fm/lorepodcast",
}


def parse_duration_to_seconds(duration_str):
    """Convert itunes:duration (HH:MM:SS, MM:SS, or seconds) to seconds."""
    if not duration_str:
        return None
    duration_str = str(duration_str).strip()
    if duration_str.isdigit():
        return int(duration_str)
    parts = duration_str.split(":")
    parts = [int(p) for p in parts]
    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    elif len(parts) == 2:
        m, s = parts
        return m * 60 + s
    elif len(parts) == 1:
        return parts[0]
    return None


def fetch_feed(show_id, url):
    """Parse a single feed and return a list of episode dicts."""
    print(f"Fetching: {show_id} -> {url}")
    feed = feedparser.parse(url)

    if feed.bozo and not feed.entries:
        print(f"  FAILED: {show_id} (bozo_exception: {getattr(feed, 'bozo_exception', 'unknown')})")
        return []

    if not feed.entries:
        print(f"  WARNING: {show_id} returned 0 entries")
        return []

    episodes = []
    for entry in feed.entries:
        audio_url = None
        for link in entry.get("links", []):
            if link.get("type", "").startswith("audio"):
                audio_url = link.get("href")
                break

        duration_raw = entry.get("itunes_duration")
        duration_sec = parse_duration_to_seconds(duration_raw)

        episodes.append({
            "show_id": show_id,
            "episode_title": entry.get("title", ""),
            "published": entry.get("published", ""),
            "audio_url": audio_url,
            "duration_sec": duration_sec,
            "duration_min": round(duration_sec / 60, 1) if duration_sec else None,
        })

    print(f"  OK: {len(episodes)} episodes found")
    return episodes


def main():
    all_episodes = []
    for show_id, url in FEEDS.items():
        episodes = fetch_feed(show_id, url)
        all_episodes.extend(episodes)

    df = pd.DataFrame(all_episodes)
    out_path = "data/raw/metadata/rss_episode_index.csv"
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df)} total episodes across {df['show_id'].nunique()} shows to {out_path}")

    # Quick summary per show
    print("\nPer-show episode counts:")
    print(df.groupby("show_id").size())


if __name__ == "__main__":
    main()