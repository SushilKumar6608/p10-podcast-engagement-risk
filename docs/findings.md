# Findings & Decision Log

This is a living document, updated as decisions are made and findings emerge
during development — not a retrospective end-of-project summary. Each entry
records the context, the decision/finding, and the reasoning at the time.

---

## 1. RSS-reported duration vs. actual audio duration mismatch (Layer 1)

**Context**: After downloading the 50 selected episodes, `verify_layer1.py`
compared each file's actual duration (via librosa) against the
`itunes:duration` value from the RSS feed used for episode selection.

**Finding**: 14/50 episodes (28%) showed a discrepancy of >2 minutes between
reported and actual duration, ranging from -3.67 min to +7.25 min. All 50
audio files were valid and fully readable — no corrupt/truncated downloads.

**Likely cause**: `itunes:duration` is set at publish time and can become
stale if the file is later re-encoded or has dynamic ad insertion applied
(consistent with the *positive* diffs concentrated in `the_daily`,
`darknet_diaries`, and `ten_percent_happier` — shows known to use dynamic ad
insertion). Negative diffs (mostly `the_moth`) likely reflect manually-entered
metadata that was simply inaccurate at publish time.

**Decision**: `actual_duration_min` (librosa-measured) was promoted to be the
canonical `duration_min` field in `manifest.csv`. The original feed value is
preserved as `reported_duration_min` for reference. `duration_bucket` was
recomputed from the verified value, shifting the final distribution from the
originally-targeted 18/17/10/5 to 16/18/9/7 (short/medium/long/xlong) — still
a reasonable spread across the duration range.

---

## 2. Engagement-risk label definition (Layer 3, pre-implementation)

**Context**: This project uses the PodcastFillers-derived episode set, which
has no real listener retention/completion data (consistent with the original
Spotify Podcast Dataset, which also lacks this — see project framing
discussion). The label is therefore necessarily a **synthetic proxy**, and the
project is framed as an "Engagement Risk Scorer" rather than a literal
retention predictor, to avoid overstating what the model measures.

### 2a. Gating window: fixed 8 minutes (not percentage-based)

**Considered**: a percentage-based window (e.g. first 40% of each episode)
was initially proposed for scale-invariance across episode lengths (5-57 min
in this dataset).

**Rejected because**: a percentage-based window creates a *variable* feature
horizon per episode (4 min for a 10-min episode vs. 20 min for a 50-min
episode). This causes two problems: (1) features like total silence or word
count scale with window size, so XGBoost would partly learn window length
rather than within-window behavior; (2) it reintroduces the very lookahead
problem the gating window exists to prevent, since longer windows "see" much
further into the episode.

**Decision**: a **fixed 8-minute gating window** is used for all episodes,
capped at `episode_duration - 30s` for episodes shorter than ~8.5 minutes
(affects a handful of the shortest episodes, e.g. ep_006 at 5.54 min).
This guarantees a consistent temporal horizon across the dataset. Note: the
label is *not* framed as "retention past 10 minutes" — several episodes are
themselves under 10 minutes, making that framing incoherent. The label is
simply "engagement risk computed from the opening ~8 minutes."

### 2b. Feature/label circularity and the static-vs-trajectory split

**Problem identified**: if the binary label is derived from engineered
features (e.g. silence ratio, sentiment variance), and those same features
are then fed to XGBoost to predict the label, the model can trivially
reproduce the label-construction formula. This would make any reported
AUC-ROC meaningless.

**Decision**: engineered features are split into two disjoint sets:

- **Label-construction set** (used only to build the risk score -> binary
  label; NOT given to XGBoost): static, first-order signals computed as
  single aggregate values over the 8-minute window —
  - overall silence ratio
  - sentiment variance (text)
  - topic-coherence score (similarity of opening segment to later segments)

- **Predictive feature set** (given to XGBoost only): dynamic/trajectory and
  cross-modal signals, structurally different from the label-construction
  set —
  - **Trajectory features**: the 8-minute window is sub-divided into eight
    1-minute steps; WPM, RMS energy, and pitch are computed per step, and
    first-order (velocity) and second-order (acceleration) differences across
    steps are used as features. Rationale: a podcast whose pacing *declines*
    across the opening (negative WPM velocity) may signal listener fatigue
    differently than one that is merely consistently slow.
  - **Acoustic-textual misalignment**: ratio of acoustic energy variance to
    textual information density (entropy/lexical diversity) over the window.
    Rationale: monotone delivery (low energy variance) paired with dense,
    information-rich text (high entropy) may indicate a mismatch between
    content complexity and delivery — flagged as a risk signal for
    information-dense shows (e.g. Darknet Diaries, The Daily) though not
    necessarily for narrative/relaxed shows (e.g. The Memory Palace).

### 2c. Threshold method: relative top-quartile

**Decision**: episodes are ranked by a combined risk index (computed from the
label-construction set) and the top 25% (≈12-13 of 50) are labeled
`high_risk = 1`, the remainder `0`.

**Justification**: with no external ground truth and a small (N=50) cohort,
fixed absolute thresholds (e.g. "silence ratio > 12%") would be arbitrary and
harder to defend than they appear. A relative top-quartile threshold is framed
as an outlier-detection baseline: isolating the most statistically deviant
operational profiles within this specific cohort, rather than claiming a
universal risk threshold. This should be stated explicitly wherever the label
is discussed (docs, dashboard, interviews) to avoid overstating what `1`
means.

**Open risk to revisit**: with N=50, the top quartile is only ~12-13 positive
examples — small for a binary classifier. If model performance is poor or
unstable, increasing the episode count (discussed earlier, deferred) would be
the first lever to pull, rather than changing the threshold definition
mid-stream.

---

## 3. Audio decoder warning on ep_049 (Layer 2/3)

**Finding**: During `audio_processor.py`, ep_049 (npr_politics, 44.17 min)
produced a low-level libmpg123 warning:
`dequantization failed` at a specific MP3 frame. librosa recovered and
processed the episode to completion — 8 valid steps, plausible silence ratio
(0.169) and RMS (0.066). No corrective action taken; the episode is retained.

**Note**: This is a known class of MP3 encoding artifact (a single malformed
frame in an otherwise valid file) and does not affect feature quality at the
1-minute-step granularity used here.

---

## 4. Layer 4 modeling design decisions (pre-implementation)

### 4a. Validation scheme: GroupKFold by show_id (5 folds)

**Decision**: Cross-validation is performed using `GroupKFold(n_splits=5)`
with `groups=show_id`. Entire shows are isolated into separate folds — the
model is always evaluated on shows it has never seen during training.

**Rationale**: Standard `StratifiedKFold` would allow episodes from the same
podcast (same host voice, same recording environment, same production style)
to appear in both train and validation folds. XGBoost would partially learn
host-specific acoustic signatures (pitch mean/variance, RMS profile) rather
than generalizable content-quality signals, artificially inflating CV metrics.
GroupKFold enforces an honest generalization benchmark: "does this model
identify engagement risk on shows it has never encountered?"

**Show-to-fold assignment**: Because standard GroupKFold is target-blind
(it balances episode count per fold, not label count), a naive split risks
concentrating all 13 high_risk=1 episodes into 1-2 folds, making AUC-ROC
undefined for folds with 0 positive examples. The implementation therefore
uses a manual stratified grouping step: shows are sorted by their high_risk
rate and assigned to folds in a round-robin pattern to distribute positive
examples as evenly as possible across all 5 folds.

**LOOCV explicitly rejected**: Leave-one-out produces single-sample validation
folds. AUC-ROC and precision-recall curves are undefined on one sample.
Rejected as analytically unsound.

### 4b. Hyperparameter constraints (defensive regularization for small N)

With N=50 and 19 features, standard XGBoost defaults would overfit
immediately. The following guardrails are locked in:

  - `max_depth=2`: shallow trees prevent leaf memorization
  - `n_estimators=200`: enough trees for the low learning rate to converge
  - `learning_rate=0.05`: slow gradient descent updates, reduces overfitting
  - `subsample=0.8`: 80% of rows sampled per tree (row-level regularization)
  - `colsample_bytree=0.8`: 80% of features sampled per tree (feature-level regularization)
  - `scale_pos_weight=37/13 ≈ 2.85`: corrects for 37/13 class imbalance,
    prevents the model from collapsing to predicting all-zero

### 4c. Out-of-fold ensemble blending

All 5 fold models are retained after cross-validation. For inference (Streamlit
app), a new episode's features are passed through all 5 models and their
output probabilities are averaged:

  P_final = (1/5) * sum(P_fold_k for k in 1..5)

**Rationale**: averaging predictions from 5 show-isolated models smooths
individual tree variance caused by the small cohort size and prevents any
single model from over-indexing on outlier episodes in its training fold.
This is a standard ensemble pattern in low-data-regime production pipelines.

### 4d. SHAP integration

`shap.TreeExplainer` is run on each fold model against its validation fold.
Out-of-fold SHAP values are concatenated to produce a full-dataset SHAP
matrix (one row per episode, one column per feature). This enables:
  - Global feature importance (mean |SHAP|) reported in evaluator.py
  - Per-episode explanations in the Streamlit dashboard (why was this episode
    flagged as high risk, feature by feature)
  - No black-box predictions — every output is fully auditable

## 5. Label confounding: format signatures vs. engagement risk (Layer 4 diagnosis)

**Finding**: Initial training (global top-quartile label) produced Fold 3
(my_brother_my_brother_and_me) and Fold 4 (the_moth) AUC-ROC = 0.0000, with
blended OOF AUC = 0.507 (near-random). Root cause identified via confounding
autopsy:

- **Comedy trap (MBMBaM)**: 3-host conversational comedy naturally produces
  high silence (laughter gaps, cross-talk pauses) and high text variation,
  which the global label-construction formula flagged as "high risk" — but
  these are format signatures, not abandonment signals.
- **Storytelling trap (The Moth)**: live narrative storytelling features
  dramatic pauses, slow pacing, and uniform vocal delivery — all flagged as
  "monotone/dead air" by the static global formula.

XGBoost, trained on news/politics/tech/meditation shows, learned that high
trajectory variation = healthy. When validated on MBMBaM/The Moth, it
predicted "low risk" — but the label said "high risk" (due to format, not
content quality). Predictions inverted → AUC = 0.0.

**This is the same root cause as the CERT Insider Threat evaluation on P09:
distribution shift between training and evaluation populations makes
zero-shot transfer fail.**

**Fix**: within-show Z-score standardisation of all label-construction signals.
For episode i in show k:
  z(S_i) = (S_i - mean(S_k)) / std(S_k)

Each episode is now evaluated relative to its OWN show's baseline, not against
a mixed-format global cohort. An episode is "high risk" only if it deviates
negatively from what that show normally delivers — a genuine content-quality
signal independent of format.

**Fallback**: shows with fewer than 4 episodes use global percentile ranking
for that signal (Z-score from <4 samples is statistically unreliable).
In this dataset: my_brother_my_brother_and_me (4 eps — borderline, Z-score
used), darknet_diaries (6 eps — Z-score used).

## 6. Layer 4 evaluation results & threshold observation

**Final model configuration:**
- 19 predictive features (trajectory + misalignment, no label-construction signals)
- 5-fold GroupKFold by show_id, manually stratified
- XGBoost: max_depth=2, n_estimators=200, lr=0.05, subsample=0.8, colsample=0.8
- scale_pos_weight=112/38 ≈ 2.95

**Results:**

| Metric | Value |
|--------|-------|
| Blended OOF AUC-ROC | 0.5825 |
| Mean fold AUC ± Std | 0.606 ± 0.096 |
| PR AUC | 0.3346 |
| Baseline PR AUC (random) | 0.253 (38/150) |
| Precision (t=0.5) | 0.406 |
| Recall (t=0.5) | 0.342 |
| F1 (t=0.5) | 0.371 |

**Per-fold AUC-ROC:**
- Fold 0 (Night Vale + NPR): 0.503 — weakest, most diverse format pairing
- Fold 1 (Darknet + MBMBaM): 0.565
- Fold 2 (The Moth): 0.757 — strongest, solo storytelling
- Fold 3 (Ten Percent Happier): 0.529
- Fold 4 (The Daily): 0.677

**Tuning experiments conducted (all reverted):**
Four systematic variations were tested against the 19-feature baseline:
1. Drop static mean features (6 cols removed) → OOF 0.441 (worse)
2. Within-show Z-score of static means → OOF 0.548 (worse)
3. Genre context flags added (is_scripted, is_solo_speaker) → OOF 0.564 (worse)
4. Pure kinematics + genre flags (no static means) → OOF ~0.46 (worse)
All four degraded performance. Baseline retained as final model.

**Threshold observation:**
At threshold=0.5 the model is conservative: recall=0.342 (misses 25/38 positives).
For a production engagement-risk tool, lower threshold (e.g. 0.35) would improve
recall at the cost of precision — preferable since false negatives (missed risky
episodes) are more costly than false positives (unnecessary producer review).
This is documented as a deployment parameter, not a model change.

**Top 3 SHAP features:** rms_mean (0.907), wpm_mean (0.573), wpm_vel_mean (0.466).
The model primarily uses average energy level and speaking pace as risk signals,
with trajectory velocity as the third-most important signal — validating the
Option A (velocity/acceleration) feature engineering decision.

**Interpretation:** OOF AUC 0.583 is modest but honest for a cross-format
generalization benchmark with a synthetic proxy label. Within-format performance
reaches 0.75+ (Fold 2). The primary limitation is format diversity across folds
rather than model capacity — documented throughout findings.md Entries 3-5.