"""
01_episode_browser.py
Layer 6: Episode Browser

Displays episode metadata, risk label, transcript segments,
and per-minute feature summary for any selected episode.
"""

import os
import json
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Episode Browser", page_icon="📻", layout="wide")

MANIFEST_CSV = "data/manifest.csv"
TRANSCRIPT_DIR = "data/transcripts"
TEXT_FEATURE_DIR = "data/features/text"
AUDIO_FEATURE_DIR = "data/features/audio"
LABEL_AUDIT_PATH = "data/features/label_construction.csv"
PREDICTIONS_PATH = "data/models/evaluation/episode_predictions.csv"


@st.cache_data
def load_data():
    manifest = pd.read_csv(MANIFEST_CSV)
    audit = pd.read_csv(LABEL_AUDIT_PATH)
    preds = pd.read_csv(PREDICTIONS_PATH)
    merged = manifest.merge(audit[["episode_id", "risk_index", "high_risk"]], on="episode_id")
    merged = merged.merge(preds[["episode_id", "oof_prob", "predicted_label"]], on="episode_id")
    return merged


def load_transcript(episode_id):
    path = os.path.join(TRANSCRIPT_DIR, f"{episode_id}.json")
    with open(path) as f:
        return json.load(f)


def load_text_features(episode_id):
    path = os.path.join(TEXT_FEATURE_DIR, f"{episode_id}.json")
    with open(path) as f:
        return json.load(f)


def load_audio_features(episode_id):
    path = os.path.join(AUDIO_FEATURE_DIR, f"{episode_id}.json")
    with open(path) as f:
        return json.load(f)


st.title("📻 Episode Browser")
st.caption("Explore transcript, metadata, and risk signals per episode")

df = load_data()

# --- Sidebar filters ---
st.sidebar.header("Filter Episodes")
shows = ["All"] + sorted(df["show_id"].unique().tolist())
selected_show = st.sidebar.selectbox("Show", shows)
risk_filter = st.sidebar.radio("Risk Label", ["All", "High Risk Only", "Low Risk Only"])

filtered = df.copy()
if selected_show != "All":
    filtered = filtered[filtered["show_id"] == selected_show]
if risk_filter == "High Risk Only":
    filtered = filtered[filtered["high_risk"] == 1]
elif risk_filter == "Low Risk Only":
    filtered = filtered[filtered["high_risk"] == 0]

filtered = filtered.sort_values("risk_index", ascending=False)

# --- Episode selector ---
episode_options = [
    f"{row.episode_id} — {row.show_id} ({row.duration_min:.1f} min) "
    f"[{'🔴 HIGH RISK' if row.high_risk == 1 else '🟢 LOW RISK'}]"
    for _, row in filtered.iterrows()
]

if len(episode_options) == 0:
    st.warning("No episodes match the selected filters.")
    st.stop()

selected_label = st.selectbox("Select Episode", episode_options)
selected_id = selected_label.split(" — ")[0]
row = df[df["episode_id"] == selected_id].iloc[0]

st.markdown("---")

# --- Episode metadata ---
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Episode ID", row.episode_id)
col2.metric("Show", row.show_id.replace("_", " ").title())
col3.metric("Duration", f"{row.duration_min:.1f} min")
col4.metric("Risk Label", "🔴 HIGH" if row.high_risk == 1 else "🟢 LOW")
col5.metric("Risk Score", f"{row.risk_index:.3f}")

col6, col7 = st.columns(2)
col6.metric("OOF Probability", f"{row.oof_prob:.3f}")
col7.metric("Predicted Label", "HIGH" if row.predicted_label == 1 else "LOW")

st.markdown("---")

# --- Transcript viewer ---
st.subheader("Transcript (first 8 minutes)")
transcript = load_transcript(selected_id)
text_feat = load_text_features(selected_id)
gating_wall = text_feat.get("gating_window_min", 8.0)

segments_in_window = [
    s for s in transcript["segments"]
    if s["start"] / 60 < gating_wall
]

with st.expander(f"Show transcript ({len(segments_in_window)} segments within gating window)", expanded=True):
    for seg in segments_in_window:
        start_min = seg["start"] / 60
        end_min = seg["end"] / 60
        st.markdown(
            f"`{start_min:.2f}–{end_min:.2f} min` {seg['text']}"
        )

st.markdown("---")

# --- Per-minute feature table ---
st.subheader("Per-Minute Feature Summary (Gating Window)")

audio_feat = load_audio_features(selected_id)
text_steps = text_feat.get("per_step", [])
audio_steps = audio_feat.get("per_step", [])
n_steps = min(len(text_steps), len(audio_steps))

step_rows = []
for i in range(n_steps):
    t = text_steps[i]
    a = audio_steps[i]
    step_rows.append({
        "Minute": f"{t['start_min']:.1f}–{t['end_min']:.1f}",
        "WPM": t["words_per_minute"],
        "Sentiment": t["sentiment"],
        "Lexical Entropy": t["lexical_entropy"],
        "Empty Window": "⚠️" if t["is_empty_window"] else "",
        "RMS Energy": round(a["rms_energy"], 4),
        "Pitch Mean (Hz)": round(a["pitch_mean"], 1),
        "Silence Ratio": round(a["silence_ratio"], 3),
    })

st.dataframe(pd.DataFrame(step_rows), width='stretch')

# --- Label construction signals ---
st.subheader("Label Construction Signals")
audit = pd.read_csv(LABEL_AUDIT_PATH)
ep_audit = audit[audit["episode_id"] == selected_id].iloc[0]

lc1, lc2, lc3 = st.columns(3)
lc1.metric("Silence Ratio", f"{ep_audit['_label_silence_ratio']:.3f}")
lc2.metric("Sentiment Variance", f"{ep_audit['_label_sentiment_variance']:.4f}")
lc3.metric("Topic Coherence", f"{ep_audit['_label_topic_coherence']:.4f}")
st.caption("These signals are used ONLY for label construction — not given to XGBoost.")