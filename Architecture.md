# Architecture

## System Topology

```
RSS Feeds (7 shows)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 1: Data Acquisition                           │
│  rss_fetcher.py     → rss_episode_index.csv         │
│  episode_selector.py → selected_episodes.csv        │
│  audio_downloader.py → data/raw/audio/*.mp3         │
│  manifest.csv        (spine — all layers join here) │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 2: Transcription                              │
│  whisper_runner.py → data/transcripts/*.json        │
│  Model: faster-whisper base, int8, CPU              │
│  Output: timestamped segments + full_text           │
└──────────────────────────┬──────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌─────────────────────┐   ┌──────────────────────────┐
│ LAYER 3a: Text      │   │ LAYER 3b: Audio           │
│ text_processor.py   │   │ audio_processor.py        │
│ Per 1-min step:     │   │ Per 1-min step:           │
│  - WPM              │   │  - RMS energy             │
│  - Sentiment (VADER)│   │  - Pitch mean/variance    │
│  - Lexical entropy  │   │  - Silence ratio          │
│ Episode-level:      │   │ Episode-level:            │
│  - Sentiment var    │   │  - Overall silence ratio  │
│  - Topic coherence  │   │                           │
└──────────┬──────────┘   └──────────┬───────────────┘
           └─────────────┬───────────┘
                         ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 3c: Feature Store                             │
│  feature_store.py                                   │
│                                                     │
│  Predictive features (→ XGBoost):                  │
│   Trajectory: vel/acc of WPM, RMS, pitch (12 cols) │
│   Misalignment ratio (1 col)                       │
│   Static means/stds: wpm, rms, pitch (6 cols)      │
│   Total: 19 features                               │
│                                                     │
│  Label construction (NOT → XGBoost):               │
│   silence_ratio + sentiment_var + topic_coherence  │
│   → within-show Z-score → risk_index              │
│   → top-quartile threshold → high_risk (0/1)       │
│                                                     │
│  Output: episode_features.parquet                  │
│          label_construction.csv (audit trail)      │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 4: Modeling                                   │
│  train.py                                           │
│   - 5-fold GroupKFold by show_id                   │
│   - Manual positive-class stratification           │
│   - XGBoost (max_depth=2, lr=0.05, n_est=200)     │
│   - OOF ensemble: 5 fold models saved             │
│   - SHAP TreeExplainer per fold                    │
│                                                     │
│  evaluator.py                                       │
│   - Blended OOF AUC-ROC: 0.583                    │
│   - PR AUC: 0.335                                  │
│   - Confusion matrix, fold summary, predictions    │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 5: GenAI Summarization (v2.0 — stubbed)      │
│  llm_client.py   → Claude transcript → summary     │
│  validator.py    → factual grounding evaluation    │
└──────────────────────────┬──────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────┐
│ LAYER 6: Streamlit Dashboard                        │
│  entrypoint.py         landing page + metrics       │
│  01_episode_browser    transcript + per-min table   │
│  02_feature_war_room   19-feature inspection        │
│  03_model_insights     SHAP + folds + predictions   │
│  04_genai_curator      v2.0 stub                    │
└─────────────────────────────────────────────────────┘
```

## Data Flow

```
manifest.csv (spine)
    ├── audio_path        → Layer 2, Layer 3b
    ├── transcript_path   → Layer 3a
    ├── features_path     → Layer 4
    └── status            (pending → downloaded → transcribed)
```

## Key Architectural Invariants

1. **Gating wall**: no feature data may have `end_min > gating_window_min`. Enforced by `test_leakage_guard.py`.
2. **Feature/label disjoint sets**: label-construction signals (`_label_*` columns) are never included in `FEATURE_COLS`. Enforced by naming convention + `test_label_proxy.py`.
3. **Episode-level train/test split**: GroupKFold splits at the show level, never the episode level. No show appears in both train and validation within any fold.
4. **Resumable pipeline**: every processing script checks existing outputs before re-processing. Safe to interrupt and restart at any layer.