import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

df=pd.read_csv("ipo_training_dataset.csv")

# Sort chronologically so TimeSeriesSplit never leaks future IPOs into the past
date_col="~ListingDate" if "~ListingDate" in df.columns else "~Issue_Open_Date"
df[date_col]=pd.to_datatime(df[date_col],errors="coerce")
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