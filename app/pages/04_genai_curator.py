"""
04_genai_curator.py
Layer 6: GenAI Curator — v2.0 Roadmap (Stubbed)

This page is a placeholder for the planned Layer 5 GenAI summarization
feature: Whisper transcript → Claude (claude-sonnet-4-6) → episode summary
+ auto-tagged metadata (topics, named entities) + quality evaluation.

Deferred to v2.0. See docs/findings.md and src/summarization/ for the
planned architecture.
"""

import streamlit as st

st.set_page_config(page_title="GenAI Curator", page_icon="🤖", layout="wide")

st.title("🤖 GenAI Curator")
st.caption("Whisper transcript → Claude summarization + metadata tagging")

st.info(
    "**This feature is on the v2.0 roadmap and has not been implemented yet.**\n\n"
    "The planned architecture:\n"
    "- Feed each episode's Whisper transcript to Claude (claude-sonnet-4-6)\n"
    "- Generate: episode summary, topic tags, named entity list\n"
    "- Evaluate output quality: factual grounding to transcript, conciseness, topic coverage\n"
    "- Display per-episode summaries and evaluation scores here\n\n"
    "Implementation is scoped in `src/summarization/llm_client.py` and `src/summarization/validator.py`."
)

st.markdown("---")
st.subheader("Why this was deferred to v2.0")
st.markdown("""
The label construction, feature engineering, modeling, and evaluation pipeline (Layers 1–4)
represent the core ML engineering showcase of this project. The GenAI summarization layer
adds genuine value as a content-curation tool but is architecturally independent of the
risk-scoring pipeline.

Deferring Layer 5 allowed the v1.0 build to stay focused on:
- Rigorous feature/label separation (no circularity)
- Honest cross-format generalization evaluation (GroupKFold by show_id)
- Production-grade test coverage (38 tests across unit and integration)

Layer 5 will be implemented in v2.0 once v1.0 is shipped and validated.
""")