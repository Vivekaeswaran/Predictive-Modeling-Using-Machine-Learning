"""
train_models.py
Loads the dataset, preprocesses it, trains three classifiers,
and saves models + predictions for evaluation.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve,
)

# ── directories ───────────────────────────────────────────────────────────────
os.makedirs("output/models", exist_ok=True)
os.makedirs("output/charts", exist_ok=True)

SEED = 42

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv("data/dataset.csv")

# simple imputation for the 2 % missingness
df.fillna(df.median(numeric_only=True), inplace=True)

FEATURES = [c for c in df.columns if c != "Default"]
TARGET   = "Default"

X = df[FEATURES].values
y = df[TARGET].values

# ── split & scale ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

joblib.dump(scaler,  "output/models/scaler.pkl")
print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")

# ── model definitions ─────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1_000, random_state=SEED, class_weight="balanced"
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=10,
        random_state=SEED, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        random_state=SEED, class_weight="balanced", n_jobs=-1
    ),
}

# ── train, evaluate, save ─────────────────────────────────────────────────────
all_metrics   = {}
all_roc       = {}
all_cm        = {}
all_importances = {}

print("\nTraining models …")
for name, model in models.items():
    print(f"  ▶ {name} …", end=" ")
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_prob  = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )

    # metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    all_metrics[name] = {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1_score":  round(f1,   4),
        "auc_roc":   round(auc,  4),
    }
    all_cm[name]  = cm
    all_roc[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    # feature importances (RF & DT)
    if hasattr(model, "feature_importances_"):
        all_importances[name] = dict(
            zip(FEATURES, model.feature_importances_.round(4).tolist())
        )

    # save model
    safe = name.lower().replace(" ", "_")
    joblib.dump(model, f"output/models/{safe}.pkl")
    print(f"done  →  AUC={auc:.3f}  Acc={acc:.3f}")

# ── persist all data needed by evaluate_models.py ────────────────────────────
payload = {
    "feature_names": FEATURES,
    "metrics":       all_metrics,
    "confusion_matrices": all_cm,
    "roc_curves":    all_roc,
    "importances":   all_importances,
    "dataset_info": {
        "n_samples":  int(len(df)),
        "n_features": int(len(FEATURES)),
        "n_train":    int(X_train.shape[0]),
        "n_test":     int(X_test.shape[0]),
        "class_counts": df[TARGET].value_counts().to_dict(),
    },
}

with open("output/metrics.json", "w") as f:
    json.dump(payload, f, indent=2)

print("\n✔ All models trained. Metrics saved → output/metrics.json")
