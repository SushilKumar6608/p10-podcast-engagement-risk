"""
whisper_runner.py
Layer 2: Transcription

Transcribes every episode in manifest.csv using faster-whisper (CTranslate2,
int8 quantized) and writes timestamped JSON transcripts to data/transcripts/.

Resumable: skips episodes already marked status == "transcribed" with an
existing transcript file.

Model size and compute settings are deliberately chosen for CPU efficiency:
  - model_size: "base" (good balance for exploratory feature-engineering;
    "small"/"medium" would be the choice for an ASR-quality-focused product)
  - compute_type: "int8" (CTranslate2 quantization, ~4-5x speedup on CPU
    vs. float32, negligible accuracy loss for this use case)
"""

import os
import json
import time
import pandas as pd
from faster_whisper import WhisperModel

MANIFEST_CSV = "data/manifest.csv"
AUDIO_DIR = "data/raw/audio"
TRANSCRIPT_DIR = "data/transcripts"

MODEL_SIZE = "base"
COMPUTE_TYPE = "int8"
DEVICE = "cpu"


def transcribe_episode(model, audio_path):
    """Run faster-whisper on one file, return structured transcript dict."""
    segments_iter, info = model.transcribe(audio_path, beam_size=5)

    segments = []
    full_text_parts = []
    for seg in segments_iter:
        segments.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })
        full_text_parts.append(seg.text.strip())

    transcript = {
        "language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration_sec": round(info.duration, 2),
        "segments": segments,
        "full_text": " ".join(full_text_parts),
    }
    return transcript


def main():
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)

    # Ensure these columns can hold strings (they may load as float64 if
    # all-empty/NaN, which causes assignment errors below)
    for col in ["transcript_path", "status"]:
        if col not in manifest.columns:
            manifest[col] = ""
        manifest[col] = manifest[col].astype("object")


    print(f"Loading faster-whisper model '{MODEL_SIZE}' "
          f"(compute_type={COMPUTE_TYPE}, device={DEVICE})...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded.\n")

    total = len(manifest)
    done_now = 0
    already_done = 0
    failed = 0

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        audio_path = os.path.join(AUDIO_DIR, f"{episode_id}.mp3")
        transcript_path = os.path.join(TRANSCRIPT_DIR, f"{episode_id}.json")

        if row.get("status") == "transcribed" and os.path.exists(transcript_path):
            already_done += 1
            continue

        if not os.path.exists(audio_path):
            print(f"[{idx+1}/{total}] {episode_id}: audio file missing, skipping")
            manifest.at[idx, "status"] = "audio_missing"
            failed += 1
            continue

        print(f"[{idx+1}/{total}] Transcribing {episode_id} "
              f"({row['show_id']}, {row['duration_min']} min)...")

        start = time.time()
        try:
            transcript = transcribe_episode(model, audio_path)
            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump(transcript, f, ensure_ascii=False, indent=2)

            elapsed = time.time() - start
            n_segments = len(transcript["segments"])
            print(f"    OK: {n_segments} segments, {elapsed:.1f}s "
                  f"({transcript['duration_sec']/max(elapsed,0.01):.1f}x real-time)")

            manifest.at[idx, "transcript_path"] = transcript_path
            manifest.at[idx, "status"] = "transcribed"
            done_now += 1

        except Exception as e:
            elapsed = time.time() - start
            print(f"    ERROR after {elapsed:.1f}s: {e}")
            manifest.at[idx, "status"] = "transcription_failed"
            failed += 1

        # Save progress after every episode
        manifest.to_csv(MANIFEST_CSV, index=False)

    print("\n--- Transcription summary ---")
    print(f"Already done (skipped): {already_done}")
    print(f"Transcribed this run:   {done_now}")
    print(f"Failed:                 {failed}")
    print(f"Total:                  {total}")


if __name__ == "__main__":
    main()