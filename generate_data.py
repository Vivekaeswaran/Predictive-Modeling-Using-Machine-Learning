"""
generate_data.py
Generates a realistic synthetic loan-default classification dataset
and saves it to data/dataset.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# ── reproducibility ─────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── create output directory ──────────────────────────────────────────────────
os.makedirs("data", exist_ok=True)

# ── generate base classification data ───────────────────────────────────────
print("Generating synthetic loan-default dataset …")

X, y = make_classification(
    n_samples=1_500,
    n_features=10,
    n_informative=7,
    n_redundant=2,
    n_repeated=0,
    n_classes=2,
    weights=[0.70, 0.30],   # 70 % non-default, 30 % default
    flip_y=0.02,
    random_state=SEED,
)

# ── map raw features to realistic loan-application columns ───────────────────
df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])

rng = np.random.default_rng(SEED)

df["Age"]           = np.clip((df["f0"] * 10 + 38).astype(int),  21, 70)
df["Annual_Income"] = np.clip((df["f1"] * 15_000 + 55_000).astype(int), 18_000, 150_000)
df["Credit_Score"]  = np.clip((df["f2"] * 80 + 680).astype(int), 300, 850)
df["Loan_Amount"]   = np.clip((df["f3"] * 20_000 + 40_000).astype(int), 5_000, 150_000)
df["Loan_Term"]     = rng.choice([12, 24, 36, 48, 60], size=len(df))
df["Num_Dependents"]= np.clip((df["f4"].abs() * 2).astype(int), 0, 5)
df["Employment_Years"] = np.clip((df["f5"] * 5 + 8).astype(int), 0, 35)
df["Existing_Debt"] = np.clip((df["f6"] * 8_000 + 12_000).astype(int), 0, 60_000)
df["Monthly_Expenses"] = np.clip((df["f7"] * 500 + 2_000).astype(int), 500, 7_000)
df["Missed_Payments"]  = np.clip((df["f8"].abs() * 2).astype(int), 0, 10)

df["Default"] = y   # target  (1 = defaulted, 0 = did not default)

# ── keep only the engineered columns ────────────────────────────────────────
final_cols = [
    "Age", "Annual_Income", "Credit_Score", "Loan_Amount",
    "Loan_Term", "Num_Dependents", "Employment_Years",
    "Existing_Debt", "Monthly_Expenses", "Missed_Payments",
    "Default",
]
df = df[final_cols]

# ── introduce a small amount of realistic missingness ───────────────────────
mask_cols = ["Annual_Income", "Employment_Years", "Num_Dependents"]
for col in mask_cols:
    nan_idx = rng.choice(df.index, size=int(0.02 * len(df)), replace=False)
    df.loc[nan_idx, col] = np.nan

# ── save ─────────────────────────────────────────────────────────────────────
out_path = os.path.join("data", "dataset.csv")
df.to_csv(out_path, index=False)

print(f"  ✔ Saved {len(df):,} rows × {len(df.columns)} cols → {out_path}")
print(f"  ✔ Class distribution:\n{df['Default'].value_counts().to_string()}")
print("\nData generation complete.")
