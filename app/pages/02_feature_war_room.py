"""
02_feature_war_room.py
Layer 6: Feature War Room

Displays the full predictive feature table, per-episode feature vectors,
and rolling window trajectory metrics for inspection.
"""

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Feature War Room", page_icon="⚙️", layout="wide")

PARQUET_PATH = "data/features/episode_features.parquet"
LABEL_AUDIT_PATH = "data/features/label_construction.csv"

st.title("⚙️ Feature War Room")
st.caption("Inspect the 19 predictive feature vectors across all 150 episodes")

FEATURE_COLS = [
    "wpm_mean", "wpm_std", "wpm_vel_mean", "wpm_vel_std",
    "wpm_acc_mean", "wpm_acc_std",
    "rms_mean", "rms_std", "rms_vel_mean", "rms_vel_std",
    "rms_acc_mean", "rms_acc_std",
    "pitch_mean", "pitch_std", "pitch_vel_mean", "pitch_vel_std",
    "pitch_acc_mean", "pitch_acc_std",
    "misalignment_ratio",
]


@st.cache_data
def load_features():
    df = pd.read_parquet(PARQUET_PATH)
    audit = pd.read_csv(LABEL_AUDIT_PATH)
    audit_slim = audit[["episode_id", "risk_index"]].copy()
    if "risk_index" in df.columns:
        return df
    return df.merge(audit_slim, on="episode_id", how="left")


df = load_features()

# Guarantee risk_index exists even if parquet is stale
if "risk_index" not in df.columns:
    audit = pd.read_csv(LABEL_AUDIT_PATH)
    df = df.merge(audit[["episode_id", "risk_index"]], on="episode_id", how="left")

# --- Sidebar filters ---
st.sidebar.header("Filter")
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

st.markdown("---")

# --- Summary stats ---
st.subheader("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Episodes shown", len(filtered))
c2.metric("High Risk", int(filtered["high_risk"].sum()))
c3.metric("Low Risk", int((filtered["high_risk"] == 0).sum()))
c4.metric("Features", len(FEATURE_COLS))

st.markdown("---")

# --- Full feature table ---
st.subheader("Predictive Feature Table")
display_cols = ["episode_id", "show_id", "duration_bucket", "high_risk", "risk_index"] + FEATURE_COLS
st.dataframe(
    filtered[display_cols].reset_index(drop=True).style.format(
        {col: "{:.4f}" for col in FEATURE_COLS + ["risk_index"]}
    ),
    width="stretch",
    height=400,
)

st.markdown("---")

# --- Feature statistics by risk class ---
st.subheader("Feature Means by Risk Class")
high = filtered[filtered["high_risk"] == 1][FEATURE_COLS].mean()
low = filtered[filtered["high_risk"] == 0][FEATURE_COLS].mean()
diff = high - low

stats_df = pd.DataFrame({
    "High Risk Mean": high.round(4),
    "Low Risk Mean": low.round(4),
    "Difference (High - Low)": diff.round(4),
}).reset_index().rename(columns={"index": "Feature"})

st.dataframe(stats_df, width="stretch")
st.caption("Positive difference = feature tends to be higher for high-risk episodes.")

st.markdown("---")

# --- Feature distribution summary ---
st.subheader("Feature Distribution Summary (all episodes)")
st.dataframe(
    filtered[FEATURE_COLS].describe().round(4),
    width="stretch"
)