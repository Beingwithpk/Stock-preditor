import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

df=pd.read_csv("ipo_training_dataset.csv")

# Sort chronologically so TimeSeriesSplit never leaks future IPOs into the past
date_col="~ListingDate" if "~ListingDate" in df.columns else "~Issue_Open_Date"
df[date_col]=pd.to_datetime(df[date_col],errors="coerce")
df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

# 2. Select ONLY features known BEFORE listing day (strictly no data leakage!)
feature_cols=[
    "Issue Price (Rs.)",
    "Issue Amount (Rs.cr.)",
    "Fresh Capital (Rs.cr.)",
    "Fresh Capital as % of Issue Amount",
    "Offer for sale (Rs.cr.)",
    "Offer for sale as % of Issue Amount",
]

feature_cols=[c for c in feature_cols if c in df.columns]

X = df[feature_cols].copy()
y = df["is_profit"].astype(int)

# Simple numeric cleanup & median imputation inside fold later (or fillna 0 for Fresh/OFS)
for col in feature_cols:
    X[col]=pd.to_numeric(X[col],errors="coerce")

print(f"Training on {len(df)} IPOs sorted from {df[date_col].min().date()} to {df[date_col].max().date()}")
print(f"Baseline (always predict profit=1) accuracy: {y.mean():.3f}\n")

# 3. Time-Series Cross-Validation (4 expanding folds)
tscv = TimeSeriesSplit(n_splits=4)
aucs, f1s, accs = [], [], []
for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
    X_train, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)

    model=XGBClassifier(
        n_estimators=100,
        max_depth=3,          # Shallow trees prevent overfitting on small data (~145 rows)
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    probs=model.predict_proba(X_val)[:,1]
    preds=(probs>=0.5).astype(int)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, zero_division=0)
    auc = roc_auc_score(y_val, probs) if len(y_val.unique()) > 1 else np.nan
    accs.append(acc)
    f1s.append(f1)
    aucs.append(auc)
    print(
        f"Fold {fold} | train={len(train_idx):3d}, val={len(val_idx):2d} "
        f"| Acc={acc:.3f} | F1={f1:.3f} | ROC-AUC={auc:.3f}"
    )

print("\n--- Average Across Folds ---")
print(f"Mean Accuracy: {np.mean(accs):.3f}")
print(f"Mean F1:       {np.mean(f1s):.3f}")
print(f"Mean ROC-AUC:  {np.nanmean(aucs):.3f}")

# 4. Fit on full dataset just to inspect feature importances
X_full = X.fillna(X.median())
final_model = XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss"
)
final_model.fit(X_full, y)

importances = pd.Series(final_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature Importances (Offer Structure Baseline):")
print(importances.round(3).to_string()) 
