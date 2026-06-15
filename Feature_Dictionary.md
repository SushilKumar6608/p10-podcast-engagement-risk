# Feature Dictionary

All features are computed within the **8-minute gating window** (or episode duration − 30s for episodes shorter than 8.5 minutes). The window is divided into 8 discrete 1-minute steps. Features prefixed with `_label_` are label-construction signals and are **never** given to XGBoost.

---

## Predictive Features (given to XGBoost)

### WPM Trajectory (words per minute)

| Feature | Type | Description |
|---------|------|-------------|
| `wpm_mean` | float | Mean WPM across all 8 steps |
| `wpm_std` | float | Standard deviation of WPM across steps |
| `wpm_vel_mean` | float | Mean first-order difference of WPM (step[i+1] − step[i]) — pacing velocity |
| `wpm_vel_std` | float | Std of WPM velocity — pacing consistency |
| `wpm_acc_mean` | float | Mean second-order difference of WPM — pacing acceleration |
| `wpm_acc_std` | float | Std of WPM acceleration |

### RMS Energy Trajectory (audio loudness proxy)

| Feature | Type | Description |
|---------|------|-------------|
| `rms_mean` | float | Mean RMS energy across steps (librosa, 16kHz mono, frame=2048, hop=512) |
| `rms_std` | float | Std of RMS energy across steps |
| `rms_vel_mean` | float | Mean RMS velocity (energy change per minute) |
| `rms_vel_std` | float | Std of RMS velocity |
| `rms_acc_mean` | float | Mean RMS acceleration |
| `rms_acc_std` | float | Std of RMS acceleration |

### Pitch Trajectory (fundamental frequency)

| Feature | Type | Description |
|---------|------|-------------|
| `pitch_mean` | float | Mean F0 (Hz) across voiced frames within the gating window (pyin, F0 range 65–400Hz) |
| `pitch_std` | float | Std of pitch across steps |
| `pitch_vel_mean` | float | Mean pitch velocity (F0 change per minute) |
| `pitch_vel_std` | float | Std of pitch velocity |
| `pitch_acc_mean` | float | Mean pitch acceleration |
| `pitch_acc_std` | float | Std of pitch acceleration |

### Cross-Modal Feature

| Feature | Type | Description |
|---------|------|-------------|
| `misalignment_ratio` | float | Normalised RMS energy variance / (normalised lexical entropy + ε). Captures mismatch between acoustic delivery variability and textual complexity. Low ratio = flat/monotone delivery on dense content (engagement risk signal). |

---

## Label-Construction Signals (NOT given to XGBoost)

These signals are stored in `data/features/label_construction.csv` as an audit trail. They feed the risk index that generates the binary `high_risk` label.

| Signal | Type | Description |
|--------|------|-------------|
| `_label_silence_ratio` | float [0,1] | Fraction of audio frames below RMS threshold 0.01 within the gating window. Weight: 0.50 in risk index. |
| `_label_sentiment_variance` | float | Population variance of VADER compound sentiment scores across 8 steps. Inverted for risk index (low variance = flat delivery = high risk). Weight: 0.20. |
| `_label_topic_coherence` | float [0,1] | TF-IDF cosine similarity between step 0 text and combined text of steps 1–7. Low coherence = topic drift = high risk. Inverted for risk index. Weight: 0.30. |
| `risk_index` | float [0,1] | Weighted composite of above signals, Z-score standardised within each show before combining. |
| `high_risk` | int {0,1} | 1 if risk_index ≥ 75th percentile within dataset, else 0. Approximately 25% positive rate (38/150). |

---

## Per-Step Features (intermediate, not stored in parquet)

These are computed per episode per 1-minute step and stored in `data/features/text/{episode_id}.json` and `data/features/audio/{episode_id}.json`. The trajectory features above are derived from them.

| Signal | Source | Description |
|--------|--------|-------------|
| `words_per_minute` | text | Word count in step / step duration in minutes |
| `sentiment` | text | VADER compound score for step text (−1 to 1) |
| `lexical_entropy` | text | Shannon entropy (base 2) of word-frequency distribution for step |
| `is_empty_window` | text | True if step contains zero words (e.g. music/ad break) |
| `rms_energy` | audio | Mean RMS energy of audio frames in step |
| `pitch_mean` | audio | Mean F0 of voiced frames in step (Hz) |
| `pitch_variance` | audio | Variance of F0 of voiced frames in step |
| `silence_ratio` | audio | Fraction of frames below RMS threshold in step |

---

## Technical Notes

- **Sample rate**: 16kHz mono (librosa.load sr=16000, mono=True) — sufficient for speech F0 range and RMS; reduces memory footprint vs default 22050Hz stereo
- **Frame settings**: frame_length=2048, hop_length=512 (~32ms frames, ~16ms hop at 16kHz)
- **Pitch tracking**: librosa.pyin, fmin=65Hz, fmax=400Hz; voiced frames only for pitch_mean/variance
- **Silence threshold**: RMS < 0.01 (empirically chosen; documented here for reproducibility)
- **Gating window**: 8.0 minutes for episodes ≥ 8.5 min; max(duration − 0.5, 0.5) for shorter episodes
- **Z-score fallback**: shows with fewer than 4 episodes use global percentile rank for label signals instead of within-show Z-score