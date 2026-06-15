"""
text_processor.py
Layer 3: Feature Extraction (text modality)

For each episode's transcript, extracts:

Per 1-minute step within the gating window (steps 0-7, covering minutes
0-8, or fewer steps if the episode is shorter than 8.5 min):
  - words_per_minute
  - sentiment (VADER compound score, -1 to 1)
  - lexical_entropy (Shannon entropy of word frequency distribution)
  - is_empty_window (bool) - true if the step had zero words

Episode-level label-construction signals (static, over the full gating window):
  - sentiment_variance: variance of per-step sentiment scores
  - topic_coherence: cosine similarity (TF-IDF) between the first step's
    text and the remaining steps' combined text. LOW coherence = topic drift.

Output: one JSON per episode in data/features/text/{episode_id}.json
"""

import os
import json
import math
from collections import Counter

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MANIFEST_CSV = "data/manifest.csv"
TRANSCRIPT_DIR = "data/transcripts"
OUTPUT_DIR = "data/features/text"

GATING_WINDOW_MIN = 8.0
STEP_MIN = 1.0  # 1-minute steps
MIN_EPISODE_FOR_FULL_WINDOW = 8.5  # below this, cap window at duration - 0.5min buffer
BUFFER_MIN = 0.5


def lexical_entropy(words):
    """Shannon entropy (base 2) of the word-frequency distribution."""
    if not words:
        return 0.0
    counts = Counter(words)
    total = len(words)
    entropy = 0.0
    for c in counts.values():
        p = c / total
        entropy -= p * math.log2(p)
    return round(entropy, 4)


def get_gating_window_minutes(duration_min):
    """Return the effective gating window length in minutes for this episode."""
    if duration_min >= MIN_EPISODE_FOR_FULL_WINDOW:
        return GATING_WINDOW_MIN
    else:
        return max(duration_min - BUFFER_MIN, 0.5)  # never below 0.5 min


def segments_in_range(segments, start_min, end_min):
    """Return list of segment texts whose midpoint falls within [start_min, end_min) minutes."""
    out = []
    for seg in segments:
        mid_sec = (seg["start"] + seg["end"]) / 2.0
        mid_min = mid_sec / 60.0
        if start_min <= mid_min < end_min:
            out.append(seg["text"])
    return out


def process_episode(transcript, duration_min, analyzer):
    segments = transcript.get("segments", [])
    window_min = get_gating_window_minutes(duration_min)

    n_full_steps = int(window_min // STEP_MIN)
    remainder = window_min - n_full_steps * STEP_MIN

    step_bounds = []
    for i in range(n_full_steps):
        step_bounds.append((i * STEP_MIN, (i + 1) * STEP_MIN))
    if remainder > 0.05:  # include a final partial step if meaningful
        step_bounds.append((n_full_steps * STEP_MIN, window_min))

    per_step = []
    for (start_min, end_min) in step_bounds:
        step_len_min = end_min - start_min
        texts = segments_in_range(segments, start_min, end_min)
        full_text = " ".join(texts).strip()
        words = full_text.split()
        n_words = len(words)

        is_empty = (n_words == 0)

        if is_empty:
            wpm = 0.0
            sentiment = 0.0
            entropy = 0.0
        else:
            wpm = round(n_words / step_len_min, 2) if step_len_min > 0 else 0.0
            sentiment = round(analyzer.polarity_scores(full_text)["compound"], 4)
            entropy = lexical_entropy([w.lower() for w in words])

        per_step.append({
            "step_index": len(per_step),
            "start_min": round(start_min, 3),
            "end_min": round(end_min, 3),
            "words_per_minute": wpm,
            "sentiment": sentiment,
            "lexical_entropy": entropy,
            "is_empty_window": is_empty,
            "n_words": n_words,
        })

    # --- Episode-level label-construction signals ---

    # sentiment_variance: variance of per-step sentiment (population variance)
    sentiments = [s["sentiment"] for s in per_step]
    if len(sentiments) > 1:
        mean_s = sum(sentiments) / len(sentiments)
        sentiment_variance = round(
            sum((s - mean_s) ** 2 for s in sentiments) / len(sentiments), 6
        )
    else:
        sentiment_variance = 0.0

    # topic_coherence: TF-IDF cosine similarity between step 0's text and
    # the combined text of the remaining steps. If either side is empty,
    # coherence is undefined -> default to 1.0 (treated as "no drift detected"
    # rather than penalizing, since we can't measure it).
    first_text = " ".join(segments_in_range(segments, step_bounds[0][0], step_bounds[0][1])) \
        if step_bounds else ""
    rest_bounds = step_bounds[1:]
    rest_text = ""
    if rest_bounds:
        rest_texts = []
        for (s, e) in rest_bounds:
            rest_texts.extend(segments_in_range(segments, s, e))
        rest_text = " ".join(rest_texts)

    if first_text.strip() and rest_text.strip():
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            tfidf = vectorizer.fit_transform([first_text, rest_text])
            topic_coherence = round(float(cosine_similarity(tfidf[0], tfidf[1])[0][0]), 4)
        except ValueError:
            # e.g. empty vocabulary after stopword removal
            topic_coherence = 1.0
    else:
        topic_coherence = 1.0

    return {
        "gating_window_min": round(window_min, 3),
        "n_steps": len(per_step),
        "per_step": per_step,
        "sentiment_variance": sentiment_variance,
        "topic_coherence": topic_coherence,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)
    analyzer = SentimentIntensityAnalyzer()

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        transcript_path = os.path.join(TRANSCRIPT_DIR, f"{episode_id}.json")
        out_path = os.path.join(OUTPUT_DIR, f"{episode_id}.json")

        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript = json.load(f)

        result = process_episode(transcript, row["duration_min"], analyzer)
        result["episode_id"] = episode_id

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(f"[{idx+1}/{len(manifest)}] {episode_id}: "
              f"{result['n_steps']} steps, "
              f"sentiment_var={result['sentiment_variance']}, "
              f"topic_coherence={result['topic_coherence']}, "
              f"empty_steps={sum(1 for s in result['per_step'] if s['is_empty_window'])}")

    print(f"\nDone. Text features written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()