import time
import pandas as pd
import requests
from bs4 import BeautifulSoup

API_URL = (
    "https://webnodejs.chittorgarh.com/cloud/report/data-read/"
    "21/{page}/{month}/{year}/{fy}/0/mainboard/0"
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
    if isinstance(val, str) and "<" in val and ">" in val:
        return BeautifulSoup(val, "html.parser").get_text(strip=True)
    return val


def fetch_year(year: int, month: int = 12, page: int = 1) -> list[dict]:
    fy = f"{year}-{str(year + 1)[-2:]}"
    url = API_URL.format(page=page, month=month, year=year, fy=fy)
    params = {"search": "", "v": "11-11"}

    print(f"Fetching: {url}")
    response = requests.get(url, headers=HEADERS, params=params, timeout=15)
    response.raise_for_status()
    data = response.json()

    if "reportTableData" in data and isinstance(data["reportTableData"], list):
        return data["reportTableData"]

    print("Top-level keys:", list(data.keys()))
    raise ValueError("Could not find 'reportTableData' in response.")


def main():
    years = [2022, 2023, 2024, 2025, 2026]
    all_rows = []

    for year in years:
        try:
            rows = fetch_year(year)
            print(f"  -> Year {year}: fetched {len(rows)} rows")
            all_rows.extend(rows)
            time.sleep(1)
        except Exception as e:
            print(f"  -> Year {year}: failed ({e})")

    if not all_rows:
        print("No rows returned.")
        return

    df = pd.DataFrame(all_rows)
    for col in df.columns:
        df[col] = df[col].apply(clean_html_value)

    # Deduplicate on ~IPO ID / ~id if available, otherwise first column
    if "~IPO" in df.columns:
        dedup_col = "~IPO"
    elif "~id" in df.columns:
        dedup_col = "~id"
    else:
        dedup_col = df.columns[0]

    df = df.drop_duplicates(subset=[dedup_col], keep="last").reset_index(drop=True)

    output_file = "ipo_subscription_2022_2026.csv"
    df.to_csv(output_file, index=False, encoding="utf-8")

    print(f"\nSaved {len(df)} unique rows to {output_file}")
    print("\nColumns found:", list(df.columns))
    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    main()