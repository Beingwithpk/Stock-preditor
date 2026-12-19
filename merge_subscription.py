import pandas as pd

train_df = pd.read_csv("ipo_training_dataset.csv")
sub_df = pd.read_csv("ipo_subscription_2022_2026.csv")

print(f"Existing training dataset: {len(train_df)} rows")
print(f"Subscription dataset:      {len(sub_df)} rows")

# Clean join key
train_df["~isin"] = train_df["~isin"].astype(str).str.strip().str.upper()
sub_df["~isin"] = sub_df["~isin"].astype(str).str.strip().str.upper()

sub_valid = sub_df[sub_df["~isin"].str.startswith("IN", na=False)].copy()

sub_cols = [
    "~isin",
    "QIB (x)",
    "sNII (x)",
    "bNII (x)",
    "NII (x)",
    "Retail (x)",
    "Total (x)",
    "Applications",
]
sub_subset = sub_valid[[c for c in sub_cols if c in sub_valid.columns]].drop_duplicates(
    subset=["~isin"], keep="last"
)

# Left join so we keep all 145 labeled IPOs
merged = pd.merge(train_df, sub_subset, on="~isin", how="left")

# Clean numeric subscription columns (strip commas, 'x', whitespace)
for col in sub_cols[1:]:
    if col in merged.columns:
        merged[col] = pd.to_numeric(
            merged[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("x", "", regex=False)
            .str.strip(),
            errors="coerce",
        )

output_file = "ipo_training_v2.csv"
merged.to_csv(output_file, index=False, encoding="utf-8")

print(f"\nSaved {len(merged)} rows to {output_file}")
print("\nMissing values in new subscription features:")
print(merged[[c for c in sub_cols[1:] if c in merged.columns]].isna().sum())