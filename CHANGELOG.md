# Changelog

All notable changes to P10 — Podcast Engagement Risk Scorer are documented here.

---

## [1.0.0] — 2026-06-15

### Added
- Layer 1: RSS ingestion pipeline (7 shows, 7,268 episode index), stratified episode selector (150 episodes across 4 duration buckets), resumable audio downloader, Layer 1 verification with librosa duration cross-check
- Layer 2: faster-whisper (base, int8 CTranslate2) transcription pipeline with resumable batch processing and Layer 2 schema verification (language, confidence, word count)
- Layer 3: Dual-modality feature extraction — text (WPM, sentiment via VADER, lexical entropy per 1-minute step) and audio (RMS energy, pitch mean/variance, silence ratio via librosa at 16kHz mono); feature store assembling 19 predictive trajectory/misalignment features + within-show Z-score engagement-risk label
- Layer 4: XGBoost binary classifier with 5-fold manually-stratified GroupKFold by show_id, OOF ensemble blending (5 fold models averaged), SHAP TreeExplainer, full evaluation suite (AUC-ROC 0.583, PR AUC 0.335, confusion matrix, per-fold summary, episode-level predictions)
- Layer 5: Stubbed — `src/summarization/llm_client.py` and `validator.py` scaffolded for v2.0
- Layer 6: Streamlit dashboard — landing page, episode browser, feature war room, model insights, GenAI curator stub
- Test suite: 38 tests across 3 unit modules (leakage guard, label proxy, Whisper schema) and 1 integration module (end-to-end pipeline flow)
- Docs: `findings.md` (6 entries covering all major decisions and findings), `architecture.md`, `feature_dictionary.md`

### Key design decisions (v1.0)
- 8-minute fixed gating window to prevent lookahead leakage
- Static-vs-trajectory feature split to eliminate label/feature circularity
- Within-show Z-score label standardisation to strip format signatures
- GroupKFold by show_id with manual positive-class stratification
- OOF ensemble blending for stable inference on small N

### Known limitations (documented)
- Synthetic proxy label (no real listener retention data available)
- Cross-format generalization ceiling at N=150 (within-format AUC 0.75+, cross-format 0.50–0.58)
- CDN URL rotation on podcast hosts caused one clean-slate reset during data acquisition

---

## [2.0.0] — planned

### Planned
- Layer 5: Claude (claude-sonnet-4-6) transcript summarization + topic tagging + quality evaluation
- Per-genre XGBoost model specialization (separate models per format cluster)
- Streamlit Cloud deployment with persistent storage
- GitHub Actions CI (lint via Ruff + pytest on push)
- Expanded dataset (300+ episodes, 10+ shows)
- `docs/validation_metrics.md` — Whisper WER scoring vs ground truth transcripts