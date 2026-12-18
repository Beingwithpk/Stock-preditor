import time
import pandas as pd
import requests
from bs4 import BeautifulSoup

# Using the exact API endpoint you found in DevTools
API_URL = (
    "https://webnodejs.chittorgarh.com/cloud/report/data-read/"
    "82/{page}/{month}/{year}/{fy}/0/mainboard/0"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.chittorgarh.com/",
    "Origin": "https://www.chittorgarh.com",
}


def clean_html_value(val):
    """Strips embedded HTML tags (e.g., <a> links) if a field contains HTML."""
    if isinstance(val, str) and "<" in val and ">" in val:
        return BeautifulSoup(val, "html.parser").get_text(strip=True)
    return val


def fetch_ipo_data(year: int = 2026, month: int = 12, page: int = 1) -> list[dict]:
    fy = f"{year}-{str(year + 1)[-2:]}"
    url = API_URL.format(page=page, month=month, year=year, fy=fy)
    params = {"search": "", "v": "21-36"}

    print(f"Fetching: {url}")
    response = requests.get(url, headers=HEADERS, params=params, timeout=15)
    response.raise_for_status()

    data = response.json()

    # The main rows usually live under 'reportTableData'
    if "reportTableData" in data and isinstance(data["reportTableData"], list):
        return data["reportTableData"]

    # Fallback: print top-level keys so we can adjust if the key name differs
    print("Top-level keys returned:", list(data.keys()))
    raise ValueError("Could not find 'reportTableData' in the API JSON response.")

def fetch_multi_year(years:list[int])->pd.DataFrame:
    all_rows=[]
    for year in years:
        try:
            rows=fetch_ipo_data(year=year,month=12,page=1)
            print(f"  -> Year {year}: fetched {len(rows)} rows")
            all_rows.extend(rows)
            time.sleep(1)
        except Exception as e:
            print(f"  -> Year {year}: failed ({e})")

    if not all_rows:
        return pd.DataFrame()
    df=pd.DataFrame(all_rows)
    for col in df.columns:
        df[col]=df[col].apply(clean_html_value)

    dedup_cols=["~IPO"] if "~IPO" in df.columns else ["Company", "Opening Date"]
    df = df.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    return df


def main():
    years = [2022, 2023, 2024, 2025, 2026]
    df = fetch_multi_year(years)
    if df.empty:
        print("No rows returned.")
        return

    output_file = "mainboard_ipos_2022_2026.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"\nSaved {len(df)} unique IPO rows to {output_file}")
    print("\nMissing values in key columns:")
    key_cols = [
        "Company",
        "Issue Price (Rs.)",
        "Issue Amount (Rs.cr.)",
        "Fresh Capital as % of Issue Amount",
        "Offer for sale as % of Issue Amount",
        "~nse_symbol",
        "~bse_script_code",
        "~ListingDate",
    ]
    existing = [c for c in key_cols if c in df.columns]
    print(df[existing].isna().sum())


if __name__ == "__main__":
    main()