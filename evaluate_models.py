"""
evaluate_models.py
Reads output/metrics.json + dataset + saved models, then generates 8 charts:
  1. Confusion Matrices        (one per model)
  2. ROC Curves                (all models overlaid)
  3. Feature Importance        (Random Forest)
  4. Model Comparison          (grouped bar chart)
  5. Precision-Recall Curves   (all models overlaid)   [NEW]
  6. Score Distribution        (predicted prob histograms) [NEW]
  7. Feature Correlation Heatmap (dataset features)    [NEW]
  8. Class & Feature Distribution (target + top features)  [NEW]
All charts saved as PNG to output/charts/.
"""

import json, os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, average_precision_score

# ── config ────────────────────────────────────────────────────────────────────
os.makedirs("output/charts", exist_ok=True)

DARK_BG  = "#0f1117"
CARD_BG  = "#1a1d2e"
ACCENT1  = "#7c3aed"   # violet
ACCENT2  = "#06b6d4"   # cyan
ACCENT3  = "#f59e0b"   # amber
ACCENT4  = "#10b981"   # green
GRID_COL = "#2d2f3e"
TEXT_COL = "#e2e8f0"

MODEL_COLORS = {
    "Logistic Regression": ACCENT2,
    "Decision Tree":       ACCENT3,
    "Random Forest":       ACCENT1,
}

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    GRID_COL,
    "axes.labelcolor":   TEXT_COL,
    "xtick.color":       TEXT_COL,
    "ytick.color":       TEXT_COL,
    "text.color":        TEXT_COL,
    "grid.color":        GRID_COL,
    "grid.linewidth":    0.6,
    "font.size":         11,
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
})

# ── load metrics ──────────────────────────────────────────────────────────────
print("Loading metrics & data …")
with open("output/metrics.json") as f:
    data = json.load(f)

metrics     = data["metrics"]
cms         = data["confusion_matrices"]
roc_curves  = data["roc_curves"]
importances = data["importances"]
features    = data["feature_names"]
model_names = list(metrics.keys())

# ── reload dataset + models for new charts ────────────────────────────────────
SEED = 42
df_full = pd.read_csv("data/dataset.csv")
df_full.fillna(df_full.median(numeric_only=True), inplace=True)

X = df_full[features].values
y = df_full["Default"].values
_, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
scaler = joblib.load("output/models/scaler.pkl")
X_test_scaled = scaler.transform(X_test)

trained_models = {}
for name in model_names:
    safe = name.lower().replace(" ", "_")
    trained_models[name] = joblib.load(f"output/models/{safe}.pkl")


# ═════════════════════════════════════════════════════════════════════════════
# 1. CONFUSION MATRICES
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Confusion matrices …")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Confusion Matrices — Loan Default Prediction",
             fontsize=16, fontweight="bold", color=TEXT_COL, y=1.02)

for ax, name in zip(axes, model_names):
    cm  = np.array(cms[name])
    acc = metrics[name]["accuracy"]
    color = MODEL_COLORS[name]
    cmap = sns.light_palette(color, as_cmap=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap,
        linewidths=1.5, linecolor=DARK_BG, ax=ax, cbar=False,
        annot_kws={"size": 18, "weight": "bold", "color": "#ffffff"},
    )
    ax.set_title(f"{name}\nAccuracy: {acc:.1%}", color=color, pad=12)
    ax.set_xlabel("Predicted Label", labelpad=8)
    ax.set_ylabel("True Label", labelpad=8)
    ax.set_xticklabels(["No Default", "Default"], fontsize=10)
    ax.set_yticklabels(["No Default", "Default"], fontsize=10, rotation=0)

plt.tight_layout()
plt.savefig("output/charts/confusion_matrices.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ confusion_matrices.png")


# ═════════════════════════════════════════════════════════════════════════════
# 2. ROC CURVES
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ ROC curves …")
fig, ax = plt.subplots(figsize=(8, 6.5))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(CARD_BG)
ax.plot([0, 1], [0, 1], color=GRID_COL, linewidth=1.5, linestyle="--",
        label="Random Classifier (AUC = 0.50)")

for name in model_names:
    fpr = roc_curves[name]["fpr"]
    tpr = roc_curves[name]["tpr"]
    auc = metrics[name]["auc_roc"]
    ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2.5,
            label=f"{name}  (AUC = {auc:.3f})")
    ax.fill_between(fpr, 0, tpr, alpha=0.06, color=MODEL_COLORS[name])

ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve — All Models", fontsize=15, fontweight="bold")
ax.legend(loc="lower right", fontsize=10, framealpha=0.25, edgecolor=GRID_COL)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/charts/roc_curves.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ roc_curves.png")


# ═════════════════════════════════════════════════════════════════════════════
# 3. FEATURE IMPORTANCE
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Feature importance …")
rf_imp = importances.get("Random Forest", {})
if rf_imp:
    sorted_items = sorted(rf_imp.items(), key=lambda x: x[1])
    feat_names = [i[0] for i in sorted_items]
    feat_vals  = [i[1] for i in sorted_items]
    n = len(feat_names)
    colors = [
        f"#{int(0x7c + (0x06-0x7c)*(i/(n-1))):02x}"
        f"{int(0x3a + (0xb6-0x3a)*(i/(n-1))):02x}"
        f"{int(0xed + (0xd4-0xed)*(i/(n-1))):02x}"
        for i in range(n)
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
    bars = ax.barh(feat_names, feat_vals, color=colors, edgecolor=DARK_BG, height=0.65)
    for bar, val in zip(bars, feat_vals):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9, color=TEXT_COL)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title("Feature Importance — Random Forest", fontsize=15, fontweight="bold")
    ax.set_xlim(0, max(feat_vals) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("output/charts/feature_importance.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print("     ✔ feature_importance.png")


# ═════════════════════════════════════════════════════════════════════════════
# 4. MODEL COMPARISON BAR CHART
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Model comparison …")
metric_keys   = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
x      = np.arange(len(metric_keys))
width  = 0.25
n      = len(model_names)
offsets = np.linspace(-(n-1)*width/2, (n-1)*width/2, n)

fig, ax = plt.subplots(figsize=(13, 6.5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
for i, name in enumerate(model_names):
    vals = [metrics[name][k] for k in metric_keys]
    bars = ax.bar(x + offsets[i], vals, width, label=name,
                  color=MODEL_COLORS[name], edgecolor=DARK_BG, alpha=0.92)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=MODEL_COLORS[name], fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=11)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score", fontsize=12)
ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
ax.legend(loc="upper right", fontsize=10, framealpha=0.25, edgecolor=GRID_COL)
ax.grid(axis="y", alpha=0.3)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("output/charts/model_comparison.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ model_comparison.png")


# ═════════════════════════════════════════════════════════════════════════════
# 5. PRECISION-RECALL CURVES  [NEW]
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Precision-Recall curves …")
fig, ax = plt.subplots(figsize=(8, 6.5))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

baseline = y_test.sum() / len(y_test)
ax.axhline(baseline, color=GRID_COL, linewidth=1.5, linestyle="--",
           label=f"No-Skill Baseline (P = {baseline:.2f})")

for name in model_names:
    model = trained_models[name]
    y_prob = (model.predict_proba(X_test_scaled)[:, 1]
              if hasattr(model, "predict_proba")
              else model.decision_function(X_test_scaled))
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    color = MODEL_COLORS[name]
    ax.plot(rec, prec, color=color, linewidth=2.5,
            label=f"{name}  (AP = {ap:.3f})")
    ax.fill_between(rec, baseline, prec, alpha=0.07, color=color)

ax.set_xlim([-0.02, 1.02]); ax.set_ylim([0, 1.05])
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curve — All Models", fontsize=15, fontweight="bold")
ax.legend(loc="upper right", fontsize=10, framealpha=0.25, edgecolor=GRID_COL)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("output/charts/precision_recall.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ precision_recall.png")


# ═════════════════════════════════════════════════════════════════════════════
# 6. SCORE DISTRIBUTION  [NEW]
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Score distribution …")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Predicted Probability Distributions (Test Set)",
             fontsize=16, fontweight="bold", color=TEXT_COL, y=1.02)

for ax, name in zip(axes, model_names):
    model = trained_models[name]
    y_prob = (model.predict_proba(X_test_scaled)[:, 1]
              if hasattr(model, "predict_proba")
              else model.decision_function(X_test_scaled))
    color = MODEL_COLORS[name]
    ax.set_facecolor(CARD_BG)

    # class 0 and class 1 distributions
    prob0 = y_prob[y_test == 0]
    prob1 = y_prob[y_test == 1]
    bins  = np.linspace(0, 1, 30)

    ax.hist(prob0, bins=bins, alpha=0.65, color=ACCENT4,   label="No Default (0)", edgecolor=DARK_BG)
    ax.hist(prob1, bins=bins, alpha=0.65, color="#f43f5e",  label="Default (1)",    edgecolor=DARK_BG)
    ax.axvline(0.5, color=TEXT_COL, linewidth=1.2, linestyle="--", alpha=0.7, label="Threshold 0.5")

    auc = metrics[name]["auc_roc"]
    ax.set_title(f"{name}\nAUC = {auc:.3f}", color=color, pad=10)
    ax.set_xlabel("Predicted Probability of Default", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.legend(fontsize=9, framealpha=0.25, edgecolor=GRID_COL)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("output/charts/score_distribution.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ score_distribution.png")


# ═════════════════════════════════════════════════════════════════════════════
# 7. FEATURE CORRELATION HEATMAP  [NEW]
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Feature correlation heatmap …")
corr = df_full[features + ["Default"]].corr()

fig, ax = plt.subplots(figsize=(11, 9))
fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)

cmap = sns.diverging_palette(260, 20, as_cmap=True)  # purple–white–red
mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True          # show full matrix

sns.heatmap(
    corr, ax=ax, cmap=cmap, center=0,
    vmin=-1, vmax=1, linewidths=0.5, linecolor=DARK_BG,
    annot=True, fmt=".2f", annot_kws={"size": 8.5},
    cbar_kws={"shrink": 0.8, "label": "Pearson r"},
)
ax.set_title("Feature Correlation Matrix", fontsize=15, fontweight="bold", pad=14)
ax.tick_params(axis="x", rotation=40, labelsize=9)
ax.tick_params(axis="y", rotation=0,  labelsize=9)

plt.tight_layout()
plt.savefig("output/charts/correlation_heatmap.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ correlation_heatmap.png")


# ═════════════════════════════════════════════════════════════════════════════
# 8. CLASS & FEATURE DISTRIBUTION  [NEW]
# ═════════════════════════════════════════════════════════════════════════════
print("  ▶ Class & feature distributions …")
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor(DARK_BG)
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.38)

# ── class donut chart (top-left) ──
ax0 = fig.add_subplot(gs[0, 0])
ax0.set_facecolor(CARD_BG)
counts = df_full["Default"].value_counts().sort_index()
labels = ["No Default", "Default"]
colors_donut = [ACCENT4, "#f43f5e"]
wedges, texts, autotexts = ax0.pie(
    counts, labels=labels, autopct="%1.1f%%",
    colors=colors_donut, startangle=90,
    wedgeprops={"edgecolor": DARK_BG, "linewidth": 2},
    textprops={"color": TEXT_COL, "fontsize": 10},
    pctdistance=0.75,
)
for at in autotexts:
    at.set_fontweight("bold"); at.set_fontsize(11)
# draw donut hole
centre_circle = plt.Circle((0, 0), 0.55, fc=CARD_BG)
ax0.add_patch(centre_circle)
ax0.set_title("Class Distribution", fontweight="bold", pad=10, color=TEXT_COL)

# ── top 3 most important features boxplots ──
top_feats = sorted(rf_imp.items(), key=lambda x: x[1], reverse=True)[:3]
bp_colors = [ACCENT1, ACCENT2, ACCENT3]

for idx, (feat, _) in enumerate(top_feats):
    ax = fig.add_subplot(gs[0, idx + 1])
    ax.set_facecolor(CARD_BG)
    d0 = df_full.loc[df_full["Default"] == 0, feat]
    d1 = df_full.loc[df_full["Default"] == 1, feat]
    bp = ax.boxplot(
        [d0, d1],
        patch_artist=True,
        medianprops={"color": TEXT_COL, "linewidth": 2},
        whiskerprops={"color": GRID_COL},
        capprops={"color": GRID_COL},
        flierprops={"marker": "o", "markerfacecolor": GRID_COL, "markersize": 3},
    )
    bp["boxes"][0].set_facecolor(ACCENT4 + "99")
    bp["boxes"][1].set_facecolor("#f43f5e99")
    ax.set_xticklabels(["No Default", "Default"], fontsize=9)
    ax.set_title(feat.replace("_", " "), fontweight="bold", pad=8,
                 color=bp_colors[idx])
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# ── histograms for bottom 4 features ──
bottom_feats = ["Age", "Credit_Score", "Annual_Income", "Missed_Payments"]
hist_colors  = [ACCENT1, ACCENT2, ACCENT3, ACCENT4]

for idx, feat in enumerate(bottom_feats):
    ax = fig.add_subplot(gs[1, idx])
    ax.set_facecolor(CARD_BG)
    d0 = df_full.loc[df_full["Default"] == 0, feat].dropna()
    d1 = df_full.loc[df_full["Default"] == 1, feat].dropna()
    bins = 25
    ax.hist(d0, bins=bins, alpha=0.60, color=ACCENT4,   label="No Default", edgecolor=DARK_BG)
    ax.hist(d1, bins=bins, alpha=0.60, color="#f43f5e",  label="Default",    edgecolor=DARK_BG)
    ax.set_title(feat.replace("_", " "), fontweight="bold", pad=8, color=hist_colors[idx])
    ax.set_xlabel("Value", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.legend(fontsize=8, framealpha=0.25, edgecolor=GRID_COL)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

fig.suptitle("Dataset Distribution Analysis",
             fontsize=17, fontweight="bold", color=TEXT_COL, y=1.01)
plt.savefig("output/charts/data_distribution.png", dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print("     ✔ data_distribution.png")

print("\n✔ All 8 charts generated → output/charts/")
