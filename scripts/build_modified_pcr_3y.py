import csv
import math
import os
from datetime import datetime


def _parse_date(val):
    s = str(val or "").strip()
    if not s:
        return None
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s[:11], fmt).date()
        except ValueError:
            continue
    return None


def compute_band_pcr_from_strikes(strike_rows, spot_close, dte, trade_date, symbol):
    """
    strike_rows: list of dicts with keys 'strike', 'call_oi', 'put_oi'
    """
    sym = str(symbol or "").strip().upper()
    d_str = str(trade_date or "").strip()
    spot_val = float(spot_close) if spot_close not in (None, "") else math.nan
    dte_val = int(dte) if dte not in (None, "") else ""

    if math.isnan(spot_val) or spot_val <= 0 or not strike_rows:
        return {
            "Date": d_str,
            "Symbol": sym,
            "Spot": "" if math.isnan(spot_val) else round(spot_val, 2),
            "DTE": dte_val,
            "PCR_All": "",
            "PCR_5pct": "",
            "PCR_10pct": "",
            "Band_OI_10pct": 0,
        }

    lo5, hi5 = spot_val * 0.95, spot_val * 1.05
    lo10, hi10 = spot_val * 0.90, spot_val * 1.10

    all_c = all_p = 0.0
    c5 = p5 = 0.0
    c10 = p10 = 0.0

    for r in strike_rows:
        try:
            k = float(r.get("strike", 0))
            coi = float(r.get("call_oi", 0) or 0)
            poi = float(r.get("put_oi", 0) or 0)
        except (TypeError, ValueError):
            continue
        if math.isnan(k) or k <= 0:
            continue
        if math.isnan(coi) or coi < 0:
            coi = 0.0
        if math.isnan(poi) or poi < 0:
            poi = 0.0

        all_c += coi
        all_p += poi
        if lo5 <= k <= hi5:
            c5 += coi
            p5 += poi
        if lo10 <= k <= hi10:
            c10 += coi
            p10 += poi

    pcr_all = round(all_p / all_c, 4) if all_c > 0 else ""
    pcr_5 = round(p5 / c5, 4) if c5 > 0 else ""
    pcr_10 = round(p10 / c10, 4) if c10 > 0 else ""

    return {
        "Date": d_str,
        "Symbol": sym,
        "Spot": round(spot_val, 2),
        "DTE": dte_val,
        "PCR_All": pcr_all,
        "PCR_5pct": pcr_5,
        "PCR_10pct": pcr_10,
        "Band_OI_10pct": int(round(c10 + p10)),
    }


def upsert_and_export_3y_history(
    new_daily_rows,
    data_dir="data",
    lookback_days=750,
    min_active_days=700,
    rolling_sheet_days=60,
):
    os.makedirs(data_dir, exist_ok=True)
    full_3y_path = os.path.join(data_dir, "fno_history_3y.csv")
    roll_60d_path = os.path.join(data_dir, "fno_history_60d_pcr.csv")
    latest_path = os.path.join(data_dir, "latest_modified_pcr.csv")

    cols = ["Date", "Symbol", "Spot", "DTE", "PCR_All", "PCR_5pct", "PCR_10pct", "Band_OI_10pct"]
    records_by_key = {}

    if os.path.exists(full_3y_path) and os.path.getsize(full_3y_path) > 0:
        with open(full_3y_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                d = str(row.get("Date", "") or "").strip()
                s = str(row.get("Symbol", "") or "").strip().upper()
                if d and s:
                    records_by_key[(d, s)] = {c: str(row.get(c, "") or "").strip() for c in cols}

    for r in new_daily_rows:
        d = str(r.get("Date", "") or "").strip()
        s = str(r.get("Symbol", "") or "").strip().upper()
        if d and s:
            records_by_key[(d, s)] = {c: "" if r.get(c) is None else str(r.get(c)) for c in cols}

    all_rows = list(records_by_key.values())
    all_dates = sorted({
        _parse_date(rec["Date"]) for rec in all_rows if _parse_date(rec["Date"]) is not None
    })
    window_dates = set(all_dates[-lookback_days:])

    win_rows = [
        rec for rec in all_rows
        if _parse_date(rec["Date"]) in window_dates
    ]

    sym_days = {}
    for rec in win_rows:
        dt_obj = _parse_date(rec["Date"])
        if dt_obj is not None:
            sym_days.setdefault(rec["Symbol"], set()).add(dt_obj)

    eligible_syms = {sym for sym, dset in sym_days.items() if len(dset) >= min_active_days}

    max_days_seen = max((len(dset) for dset in sym_days.values()), default=0)
    if max_days_seen >= min_active_days:
        filtered_3y = [rec for rec in win_rows if rec["Symbol"] in eligible_syms]
    else:
        filtered_3y = win_rows

    filtered_3y.sort(key=lambda x: (str(_parse_date(x["Date"]) or x["Date"]), x["Symbol"]))

    with open(full_3y_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(filtered_3y)

    recent_60_dates = set(all_dates[-rolling_sheet_days:])
    roll_60d = [rec for rec in filtered_3y if _parse_date(rec["Date"]) in recent_60_dates]
    with open(roll_60d_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(roll_60d)

    latest_dt = max(all_dates) if all_dates else None
    latest_rows = [rec for rec in filtered_3y if _parse_date(rec["Date"]) == latest_dt] if latest_dt else []
    latest_rows.sort(key=lambda x: x["Symbol"])
    with open(latest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(latest_rows)

    return {
        "history_3y": full_3y_path,
        "history_60d": roll_60d_path,
        "latest": latest_path,
        "eligible_count": len(eligible_syms),
    }
