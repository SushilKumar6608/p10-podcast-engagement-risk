"""
entrypoint.py
Layer 6: Streamlit App - Entry Point

Main landing page for the P10 Podcast Engagement Risk Scorer.
Provides project overview, pipeline summary, and navigation to sub-pages.
"""

import streamlit as st

st.set_page_config(
    page_title="P10 — Podcast Engagement Risk Scorer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎙️ Podcast Engagement Risk Scorer")
st.caption("P10 — End-to-end ML pipeline for podcast content quality analysis")

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Episodes", "150")
with col2:
    st.metric("Shows", "7")
with col3:
    st.metric("OOF AUC-ROC", "0.583")
with col4:
    st.metric("Test Suite", "38/38 ✅")

st.markdown("---")

st.subheader("Project Overview")
st.markdown("""
This dashboard presents the outputs of a 6-layer ML pipeline that scores podcast episodes
for **engagement risk** — identifying episodes whose opening 8 minutes show content-quality
signals associated with listener abandonment.

**Pipeline layers:**
- **Layer 1** — RSS ingestion, episode selection (150 episodes, 7 shows), audio download
- **Layer 2** — faster-whisper (base, int8 CTranslate2) transcription — ~7hrs CPU runtime
- **Layer 3** — Dual-modality feature extraction: text (WPM, sentiment, topic coherence) + audio (RMS, pitch, silence)
- **Layer 4** — XGBoost classifier with 5-fold GroupKFold by show_id + OOF ensemble blending + SHAP
- **Layer 5** — GenAI summarization via Claude (v2.0 roadmap)
- **Layer 6** — This dashboard
""")

st.subheader("Key Design Decisions")
st.markdown("""
- **8-minute fixed gating window** — all features extracted from the first 8 minutes only,
  preventing lookahead leakage past the engagement evaluation boundary
- **Static-vs-trajectory feature split** — label constructed from static signals (silence ratio,
  sentiment variance, topic coherence); XGBoost trained on trajectory signals (velocity,
  acceleration, misalignment ratio) to avoid circularity
- **Within-show Z-score label standardisation** — strips format signatures (comedy shows
  naturally have more silence; storytelling shows have slower pacing) to isolate genuine
  within-show content deviations
- **GroupKFold by show_id** — prevents host acoustic signature leakage across folds
""")

st.subheader("Navigate")
st.markdown("""
Use the sidebar to explore:
- **Episode Browser** — transcript viewer and audio metadata per episode
- **Feature War Room** — per-minute trajectory metrics and feature inspection
- **Model Insights** — SHAP importance, fold performance, OOF predictions
- **GenAI Curator** — *(v2.0 roadmap — stubbed)*
""")

st.markdown("---")
st.caption("Built by Sushil Kumar · MSc AI & Automation · University West, Sweden · 2026")