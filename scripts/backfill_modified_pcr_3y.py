import csv
import inspect
import io
import json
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
HISTORY_RETENTION_DAYS = 55
SNAPSHOT_RETENTION_DAYS = 20

SYMBOL_ALIASES = {
    "ICICIPRULI": "ICICILIFE",
    "LTIM": "LTM",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

session = requests.Session()
session.headers.update(HEADERS)


def _canonical_symbol(sym):
    s = str(sym or "").strip().upper()
    return SYMBOL_ALIASES.get(s, s)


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


def invoke_extractor(csv_text, dt, prior_spots_by_sym=None, prior_fut_hist_by_sym=None):
    """Calls extract_modified_pcr_rows_from_bhavcopy with optional history context if supported."""
    sig = inspect.signature(extract_modified_pcr_rows_from_bhavcopy)
    kwargs = {}
    if "prior_spots_by_sym" in sig.parameters and prior_spots_by_sym is not None:
        kwargs["prior_spots_by_sym"] = prior_spots_by_sym
    if "prior_fut_hist_by_sym" in sig.parameters and prior_fut_hist_by_sym is not None:
        kwargs["prior_fut_hist_by_sym"] = prior_fut_hist_by_sym
    return extract_modified_pcr_rows_from_bhavcopy(csv_text, dt, **kwargs)


def write_rolling_strike_snapshots(snap_records, data_dir="data", keep_days=SNAPSHOT_RETENTION_DAYS):
    """Maintains a compact rolling 20-trading-day OTM strike snapshot CSV for spot-frozen deltas."""
    if not snap_records:
        return
    os.makedirs(data_dir, exist_ok=True)
    snap_path = os.path.join(data_dir, "fno_strike_snap_20d.csv")

    by_key = {}
    if os.path.exists(snap_path) and os.path.getsize(snap_path) > 0:
        with open(snap_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                dt = str(row.get("Date", "") or "").strip()
                sym = str(row.get("Symbol", "") or "").strip().upper()
                if dt and sym:
                    by_key[(dt, sym)] = {
                        "Date": dt,
                        "Symbol": sym,
                        "Spot_Close": row.get("Spot_Close", ""),
                        "Vol_21D": row.get("Vol_21D", ""),
                        "OTM_Strike_JSON": row.get("OTM_Strike_JSON", "[]"),
                    }

    for rec in snap_records:
        dt = str(rec.get("Date", "") or "").strip()
        sym = str(rec.get("Symbol", "") or "").strip().upper()
        if dt and sym:
            by_key[(dt, sym)] = {
                "Date": dt,
                "Symbol": sym,
                "Spot_Close": rec.get("Spot_Close", ""),
                "Vol_21D": rec.get("Vol_21D", ""),
                "OTM_Strike_JSON": rec.get("OTM_Strike_JSON")
                if isinstance(rec.get("OTM_Strike_JSON"), str)
                else json.dumps(rec.get("OTM_Strike_JSON", []), separators=(",", ":")),
            }

    all_dates = sorted({k[0] for k in by_key.keys()})
    keep_date_set = set(all_dates[-keep_days:])
    pruned = [v for (dt, _), v in sorted(by_key.items()) if dt in keep_date_set]

    with open(snap_path, "w", encoding="utf-8", newline="") as f:
        fieldnames = ["Date", "Symbol", "Spot_Close", "Vol_21D", "OTM_Strike_JSON"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pruned)


def run_backfill(target_new_trading_days=80, max_calendar_lookback=1150):
    data_dir = "data"
    os.makedirs(os.path.join(data_dir, "history"), exist_ok=True)
    full_3y_path = os.path.join(data_dir, "fno_history_3y.csv")
    existing_dates = load_existing_dates(full_3y_path)
    print(f"Already archived trading dates in fno_history_3y.csv: {len(existing_dates)}")

    now_ist = datetime.now(IST).date()
    collected_rows = []
    collected_snaps = []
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

        hist_cache = os.path.join(data_dir, "history", f"fo_{ymd}.csv")
        if os.path.exists(hist_cache) and os.path.getsize(hist_cache) > 1000:
            with open(hist_cache, "r", encoding="utf-8", errors="replace") as f:
                csv_text = f.read()
        else:
            csv_text = download_archive_fo_bhavcopy(dt)
            time.sleep(0.45)

        if not csv_text:
            continue

        extracted = invoke_extractor(csv_text, dt)
        day_rows = []
        if isinstance(extracted, dict):
            day_rows = extracted.get("rows", [])
            collected_snaps.extend(extracted.get("snapshots", []))
        elif isinstance(extracted, tuple) and len(extracted) == 2:
            day_rows, snaps = extracted
            if isinstance(snaps, list):
                collected_snaps.extend(snaps)
        else:
            day_rows = extracted or []

        if day_rows:
            for r in day_rows:
                if isinstance(r, dict):
                    r.pop("_b3_aux", None)
            collected_rows.extend(day_rows)
            fetched_days += 1
            if fetched_days % 10 == 0:
                print(f"Parsed {fetched_days}/{target_new_trading_days} new trading days (latest: {ymd})...")

    if not collected_rows:
        print("No additional historical trading days found to backfill.")
        return

    if collected_snaps:
        write_rolling_strike_snapshots(collected_snaps, data_dir=data_dir, keep_days=SNAPSHOT_RETENTION_DAYS)

    sig = inspect.signature(upsert_and_export_3y_history)
    kwargs = {
        "new_daily_rows": collected_rows,
        "data_dir": data_dir,
        "lookback_days": 750,
        "min_active_days": 700,
        "rolling_sheet_days": HISTORY_RETENTION_DAYS,
    }
    if "strike_snapshots" in sig.parameters:
        kwargs["strike_snapshots"] = collected_snaps

    res = upsert_and_export_3y_history(**kwargs)
    eligible_count = res.get("eligible_count", "N/A") if isinstance(res, dict) else "N/A"
    print(
        f"Backfill batch complete: added {fetched_days} trading days ({len(collected_rows)} symbol-days). "
        f"Eligible 3Y F&O symbols: {eligible_count}."
    )


if __name__ == "__main__":
    days_arg = int(os.environ.get("TARGET_NEW_DAYS", "80"))
    run_backfill(target_new_trading_days=days_arg)
