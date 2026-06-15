"""
audio_processor.py
Layer 3: Feature Extraction (audio modality)

For each episode's audio file, extracts (within the same gating window used
by text_processor.py, in matching 1-minute steps):

Per step:
  - rms_energy: root-mean-square energy (loudness proxy)
  - pitch_mean: mean fundamental frequency (Hz), voiced frames only
  - pitch_variance: variance of fundamental frequency, voiced frames only
  - silence_ratio: fraction of frames below an energy threshold

Episode-level label-construction signal:
  - overall_silence_ratio: fraction of the gating window below the
    energy threshold (used for the engagement-risk label, NOT given to
    XGBoost directly)

Audio is loaded at 16kHz mono for memory efficiency (sufficient for both
RMS and pitch tracking in typical speech F0 range).

Output: one JSON per episode in data/features/audio/{episode_id}.json
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import librosa

MANIFEST_CSV = "data/manifest.csv"
AUDIO_DIR = "data/raw/audio"
OUTPUT_DIR = "data/features/audio"

SR = 16000
GATING_WINDOW_MIN = 8.0
STEP_MIN = 1.0
MIN_EPISODE_FOR_FULL_WINDOW = 8.5
BUFFER_MIN = 0.5

# Frame settings for RMS/silence (in samples at SR=16000)
FRAME_LENGTH = 2048
HOP_LENGTH = 512

# Silence threshold: frames with RMS below this are considered "silent".
# Chosen as a small absolute value appropriate for normalized-ish speech audio;
# documented here so it can be revisited if silence_ratio values look off.
SILENCE_RMS_THRESHOLD = 0.01

# pyin pitch tracking range (typical human speech F0)
FMIN = 65.0   # ~C2, below typical male voice floor
FMAX = 400.0  # above typical female voice ceiling


def get_gating_window_minutes(duration_min):
    if duration_min >= MIN_EPISODE_FOR_FULL_WINDOW:
        return GATING_WINDOW_MIN
    else:
        return max(duration_min - BUFFER_MIN, 0.5)


def process_episode(audio_path, duration_min):
    window_min = get_gating_window_minutes(duration_min)
    window_sec = window_min * 60.0

    # Load only up to the gating window (+ small margin not needed; load exact duration)
    y, sr = librosa.load(audio_path, sr=SR, mono=True, duration=window_sec)

    n_full_steps = int(window_min // STEP_MIN)
    remainder = window_min - n_full_steps * STEP_MIN
    step_bounds_min = [(i * STEP_MIN, (i + 1) * STEP_MIN) for i in range(n_full_steps)]
    if remainder > 0.05:
        step_bounds_min.append((n_full_steps * STEP_MIN, window_min))

    # Compute RMS for the whole loaded window once
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    rms_times_sec = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP_LENGTH)

    # Pitch tracking (pyin) for the whole loaded window once
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=FMIN, fmax=FMAX, sr=sr,
            frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH
        )
    f0_times_sec = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=HOP_LENGTH)

    per_step = []
    silent_frames_total = 0
    total_frames = 0

    for (start_min, end_min) in step_bounds_min:
        start_sec, end_sec = start_min * 60.0, end_min * 60.0

        rms_mask = (rms_times_sec >= start_sec) & (rms_times_sec < end_sec)
        step_rms = rms[rms_mask]

        if len(step_rms) > 0:
            rms_energy = float(np.mean(step_rms))
            silent_frames = int(np.sum(step_rms < SILENCE_RMS_THRESHOLD))
            step_silence_ratio = round(silent_frames / len(step_rms), 4)
            silent_frames_total += silent_frames
            total_frames += len(step_rms)
        else:
            rms_energy = 0.0
            step_silence_ratio = 1.0

        f0_mask = (f0_times_sec >= start_sec) & (f0_times_sec < end_sec)
        step_f0 = f0[f0_mask]
        step_voiced = voiced_flag[f0_mask] if len(voiced_flag) else np.array([])
        voiced_f0 = step_f0[step_voiced.astype(bool)] if len(step_voiced) else np.array([])
        voiced_f0 = voiced_f0[~np.isnan(voiced_f0)]

        if len(voiced_f0) > 0:
            pitch_mean = float(np.mean(voiced_f0))
            pitch_variance = float(np.var(voiced_f0))
        else:
            pitch_mean = 0.0
            pitch_variance = 0.0

        per_step.append({
            "step_index": len(per_step),
            "start_min": round(start_min, 3),
            "end_min": round(end_min, 3),
            "rms_energy": round(rms_energy, 6),
            "pitch_mean": round(pitch_mean, 2),
            "pitch_variance": round(pitch_variance, 2),
            "silence_ratio": step_silence_ratio,
        })

    overall_silence_ratio = round(silent_frames_total / total_frames, 4) if total_frames > 0 else 1.0

    return {
        "gating_window_min": round(window_min, 3),
        "n_steps": len(per_step),
        "per_step": per_step,
        "overall_silence_ratio": overall_silence_ratio,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_CSV)

    for idx, row in manifest.iterrows():
        episode_id = row["episode_id"]
        audio_path = os.path.join(AUDIO_DIR, f"{episode_id}.mp3")
        out_path = os.path.join(OUTPUT_DIR, f"{episode_id}.json")

        result = process_episode(audio_path, row["duration_min"])
        result["episode_id"] = episode_id

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(f"[{idx+1}/{len(manifest)}] {episode_id}: "
              f"{result['n_steps']} steps, "
              f"overall_silence_ratio={result['overall_silence_ratio']}, "
              f"mean_rms={np.mean([s['rms_energy'] for s in result['per_step']]):.4f}")

    print(f"\nDone. Audio features written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()