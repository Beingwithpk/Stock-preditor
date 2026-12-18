import pandas as pd

# Load both datasets
ipos_df = pd.read_csv("mainboard_ipos_2022_2026.csv")
perf_df = pd.read_csv("ipo_performance_2022_2026.csv")

print(f"Report 82 (Features): {len(ipos_df)} rows")
print(f"Report 236 (Labels):  {len(perf_df)} rows")

# Clean join key: strip whitespace and uppercase ~isin
ipos_df["~isin"] = ipos_df["~isin"].astype(str).str.strip().str.upper()
perf_df["~isin"] = perf_df["~isin"].astype(str).str.strip().str.upper()

# Drop rows with missing/invalid ISIN before joining on it
ipos_valid = ipos_df[ipos_df["~isin"].str.startswith("IN", na=False)].copy()
perf_valid = perf_df[perf_df["~isin"].str.startswith("IN", na=False)].copy()

# Select only the target & outcome columns from Report 236 to avoid duplicate columns
target_cols = [
    "~isin",
    "Listing Day Close (Rs.)",
    "Listing Day Gain (%)",
    "Current Price (Rs.)",
    "Profit/Loss (%)",
]
perf_subset = perf_valid[[c for c in target_cols if c in perf_valid.columns]].drop_duplicates(
    subset=["~isin"], keep="last"
)

# Inner join: keep IPOs where we have BOTH features and actual listing outcome
merged = pd.merge(ipos_valid, perf_subset, on="~isin", how="inner")

# Convert numeric string columns (strip %, commas, Rs.) into real floats
numeric_cols = [
    "Issue Price (Rs.)",
    "Total Issue Amount (Incl.Firm reservations) (Rs.cr.)",
    "Fresh Capital (Rs.cr.)",
    "Fresh Capital as % of Issue Amount",
    "Offer for sale (Rs.cr.)",
    "Offer for sale as % of Issue Amount",
    "Issue Amount (Rs.cr.)",
    "Listing Day Close (Rs.)",
    "Listing Day Gain (%)",
    "Current Price (Rs.)",
    "Profit/Loss (%)",
]

for col in numeric_cols:
    if col in merged.columns:
        cleaned = (
            merged[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        merged[col] = pd.to_numeric(cleaned, errors="coerce")

# Create the binary classification target: 1 = opened/closed in profit, 0 = loss/flat
merged["is_profit"] = (merged["Listing Day Gain (%)"] > 0).astype(int)

# Drop rows where our target label is missing
merged = merged.dropna(subset=["Listing Day Gain (%)"]).reset_index(drop=True)

output_file = "ipo_training_dataset.csv"
merged.to_csv(output_file, index=False, encoding="utf-8")

print(f"\nSaved {len(merged)} matched IPOs to {output_file}")
print("\nTarget distribution (is_profit):")
print(merged["is_profit"].value_counts(dropna=False))
print(f"\nWin rate (positive listing day): {merged['is_profit'].mean() * 100:.1f}%")
print("\nSample rows:")
preview_cols = [
    "Company",
    "Issue Price (Rs.)",
    "Issue Amount (Rs.cr.)",
    "Fresh Capital as % of Issue Amount",
    "Listing Day Gain (%)",
    "is_profit",
]
print(merged[[c for c in preview_cols if c in merged.columns]].head(10).to_string(index=False))