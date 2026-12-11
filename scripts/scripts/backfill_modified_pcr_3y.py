import csv
import io
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
import requests

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fetch_daily_data import extract_modified_pcr_rows_from_bhavcopy
from build_modified_pcr_3y import upsert_and_export_3y_history

IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

session = requests.Session()
session.headers.update(HEADERS)


def load_existing_dates(csv_path):
    seen = set()
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                d = str(row.get("Date", "") or "").strip()
                if len(d) == 8 and d.isdigit():
                    seen.add(d)
    return seen


def download_archive_fo_bhavcopy(dt):
    ymd = dt.strftime("%Y%m%d")
    dmy = dt.strftime("%d%m%Y")
    mon = dt.strftime("%b").upper()
    yyyy = dt.strftime("%Y")

    # Try new UDiFF F&O Bhavcopy format first (July 2024 onward), then legacy format (2023–June 2024)
    candidate_urls = [
        f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip",
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{yyyy}/{mon}/fo{dmy}bhav.csv.zip",
    ]

    for url in candidate_urls:
        try:
            r = session.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 500:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                    if csvs:
                        return zf.read(csvs[0]).decode("utf-8", errors="replace")
        except Exception:
            continue
    return None


def run_backfill(target_new_trading_days=80, max_calendar_lookback=1150):
    full_3y_path = os.path.join("data", "fno_history_3y.csv")
    existing_dates = load_existing_dates(full_3y_path)
    print(f"Already archived trading dates in fno_history_3y.csv: {len(existing_dates)}")

    now_ist = datetime.now(IST).date()
    collected_rows = []
    fetched_days = 0

    for offset in range(1, max_calendar_lookback + 1):
        if fetched_days >= target_new_trading_days:
            break

        dt = now_ist - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue

        ymd = dt.strftime("%Y%m%d")
        if ymd in existing_dates:
            continue

        hist_cache = os.path.join("data", "history", f"fo_{ymd}.csv")
        if os.path.exists(hist_cache) and os.path.getsize(hist_cache) > 1000:
            with open(hist_cache, "r", encoding="utf-8", errors="replace") as f:
                csv_text = f.read()
        else:
            csv_text = download_archive_fo_bhavcopy(dt)
            time.sleep(0.45)

        if not csv_text:
            continue

        day_rows = extract_modified_pcr_rows_from_bhavcopy(csv_text, dt)
        if day_rows:
            collected_rows.extend(day_rows)
            fetched_days += 1
            if fetched_days % 10 == 0:
                print(f"Parsed {fetched_days}/{target_new_trading_days} new trading days (latest: {ymd})...")

    if not collected_rows:
        print("No additional historical trading days found to backfill.")
        return

    res = upsert_and_export_3y_history(
        new_daily_rows=collected_rows,
        data_dir="data",
        lookback_days=750,
        min_active_days=700,
        rolling_sheet_days=60,
    )
    print(
        f"Backfill batch complete: added {fetched_days} trading days ({len(collected_rows)} symbol-days). "
        f"Eligible 3Y F&O symbols: {res['eligible_count']}."
    )


if __name__ == "__main__":
    days_arg = int(os.environ.get("TARGET_NEW_DAYS", "80"))
    run_backfill(target_new_trading_days=days_arg)
