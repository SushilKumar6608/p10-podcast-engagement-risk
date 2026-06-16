# P10 — Podcast Engagement Risk Scorer

An end-to-end ML pipeline that scores podcast episodes for **engagement risk** - identifying episodes whose opening 8 minutes show content-quality signals associated with listener abandonment.

Built as a portfolio project demonstrating production-grade ML engineering: multi-modal feature extraction, rigorous label design, cross-format generalization evaluation, and a full test suite.

---

## Pipeline Overview

| Layer | Component | Description |
|-------|-----------|-------------|
| 1 | Data Acquisition | RSS ingestion, stratified episode selection (150 episodes, 7 shows), resumable audio download |
| 2 | Transcription | faster-whisper (base, int8 CTranslate2) - ~4–5x CPU speedup over vanilla Whisper |
| 3 | Feature Extraction | Dual-modality: text (WPM trajectory, sentiment, topic coherence) + audio (RMS energy, pitch, silence ratio) |
| 4 | Modeling | XGBoost with 5-fold GroupKFold by show_id, OOF ensemble blending, SHAP explainability |
| 5 | GenAI Summarization | Claude (claude-sonnet-4-6) transcript summarization — **v2.0 roadmap** |
| 6 | Dashboard | Streamlit: episode browser, feature war room, model insights, GenAI curator (stubbed) |

---

## Key Design Decisions

**8-minute fixed gating window** — all features are extracted from the first 8 minutes of each episode only, preventing lookahead leakage past the engagement evaluation boundary. Episodes shorter than 8.5 minutes use a capped window (duration − 30s).

**Static-vs-trajectory feature split** — the engagement-risk label is constructed from static signals (overall silence ratio, sentiment variance, topic coherence). XGBoost is trained exclusively on trajectory signals (velocity/acceleration of WPM, RMS energy, pitch across 8 one-minute steps) and a cross-modal misalignment ratio — ensuring zero circularity between label construction and model training.

**Within-show Z-score label standardisation** — each episode's label-construction signals are standardised relative to its own show's baseline, stripping out production-format signatures (comedy shows naturally have more silence; storytelling shows naturally have slower pacing) to isolate genuine within-show content deviations.

**GroupKFold by show_id** — cross-validation folds are split by show, not by episode, preventing host acoustic signature leakage across train/validation boundaries. The show-to-fold assignment is manually stratified to distribute positive examples evenly across all 5 folds.

**OOF ensemble blending** — all 5 fold models are retained and used for inference. Final predictions are the average of all 5 model probabilities, smoothing individual tree variance from the small cohort size.

---

## Results

| Metric | Value |
|--------|-------|
| Blended OOF AUC-ROC | 0.583 |
| Mean fold AUC ± Std | 0.606 ± 0.096 |
| PR AUC | 0.335 (baseline random: 0.253) |
| Best fold AUC (The Moth) | 0.757 |
| Test suite | 38/38 passing |

**Top SHAP features:** `rms_mean` (0.907), `wpm_mean` (0.573), `wpm_vel_mean` (0.466), `wpm_acc_mean` (0.405), `rms_acc_mean` (0.403)

The model generalises well within similar format clusters (0.75+ AUC within-format) but faces expected cross-format challenges — documented in `docs/findings.md`.

---

## Dataset

- **Source:** 7 public podcast RSS feeds (The Moth, NPR Politics, Ten Percent Happier, Welcome to Night Vale, The Daily, Darknet Diaries, My Brother My Brother and Me)
- **Episodes:** 150, stratified by duration (35% ~10min / 35% ~20min / 20% ~30min / 10% 40–60min)
- **Audio:** downloaded directly from RSS feed URLs; actual durations verified via librosa
- **Transcripts:** faster-whisper base model, int8 quantized, CPU inference (~7hrs total runtime)
- **No proprietary data** — all sources are publicly available via RSS
- **Reproducible:** `data/raw/metadata/selected_episodes.csv` (committed to this repo) contains the exact 150 episode audio URLs used. Running `python src/ingestion/audio_downloader.py` after cloning will re-download the exact same episodes.

---

## Stack

```
Python 3.11
faster-whisper 1.2.1    # CTranslate2 Whisper transcription
librosa 0.11.0          # audio feature extraction
vaderSentiment 3.3.2    # per-step sentiment scoring
scikit-learn 1.9.0      # TF-IDF topic coherence, GroupKFold
xgboost 3.2.0           # gradient boosted classifier
shap 0.51.0             # TreeExplainer feature importance
pandas 3.0.3            # data manipulation
pyarrow 24.0.0          # parquet feature store
streamlit 1.58.0        # interactive dashboard
pytest 9.1.0            # unit and integration tests
feedparser 6.0.12       # RSS feed parsing
```

---

## Project Structure

```
p10-podcast-engagement-risk/
├── data/
│   ├── raw/audio/              # downloaded MP3s (gitignored)
│   ├── raw/metadata/           # RSS index + selected episodes CSV
│   ├── transcripts/            # Whisper JSON transcripts (gitignored)
│   ├── features/               # text/, audio/, episode_features.parquet
│   └── models/                 # fold models, OOF probs, SHAP, evaluation/
├── src/
│   ├── ingestion/              # rss_fetcher, episode_selector, audio_downloader, verify
│   ├── transcription/          # whisper_runner, verify_layer2
│   ├── features/               # text_processor, audio_processor, feature_store, verify
│   ├── modeling/               # train, evaluator
│   └── summarization/          # llm_client, validator (v2.0 stubs)
├── app/
│   ├── entrypoint.py           # Streamlit landing page
│   └── pages/                  # 01_episode_browser, 02_feature_war_room,
│                               # 03_model_insights, 04_genai_curator
├── tests/
│   ├── unit/                   # test_leakage_guard, test_label_proxy, test_whisper_hook
│   └── integration/            # test_pipeline_flow
├── docs/
│   ├── findings.md             # living research/decision log (6 entries)
│   ├── architecture.md         # system topology
│   └── feature_dictionary.md  # feature definitions and data types
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

---

## Running the Project

**Install dependencies:**
```bash
conda create -p D:\conda-envs\p10-podcast-engagement python=3.11 -y
conda activate D:\conda-envs\p10-podcast-engagement
pip install -r requirements.txt
conda install -c conda-forge ffmpeg -y
```

**Run the full pipeline (Layer 1–4):**
```bash
python src/ingestion/rss_fetcher.py
python src/ingestion/episode_selector.py
python src/ingestion/audio_downloader.py
python src/ingestion/verify_layer1.py
python src/transcription/whisper_runner.py
python src/transcription/verify_layer2.py
python src/features/text_processor.py
python src/features/audio_processor.py
python src/features/feature_store.py
python src/features/verify_layer3.py
python src/modeling/train.py
python src/modeling/evaluator.py
```

**Run tests:**
```bash
python -m pytest tests/ -v
```

**Launch dashboard:**
```bash
streamlit run app/entrypoint.py
```

---

## Known Limitations & v2.0 Roadmap

- **Synthetic proxy label** — no real listener retention data is publicly available. The engagement-risk label is a within-show Z-score composite of silence ratio, sentiment variance, and topic coherence. Explicitly documented in `docs/findings.md`.
- **Cross-format generalization** — OOF AUC 0.583 reflects the challenge of generalizing across radically different podcast formats (news, comedy, scripted fiction) with N=150. Within-format performance reaches 0.75+.
- **v2.0 roadmap:** Layer 5 GenAI summarization (Claude transcript → summary + tags + quality evaluation), per-genre model specialization, Streamlit Cloud deployment, GitHub Actions CI.

---

## Author

Sushil Kumar · MSc AI & Automation · University West, Sweden · 2026  
GitHub: [SushilKumar6608](https://github.com/SushilKumar6608)