import csv
import json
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


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def compute_vol_21d_clamped(prior_spots, current_spot):
    """
    Computes 21-trading-day horizon volatility from daily log returns
    of spot closes, clamped to [3.5%, 15.0%].
    """
    closes = [float(x) for x in (prior_spots or []) if x is not None and float(x) > 0]
    if current_spot is not None and float(current_spot) > 0:
        closes.append(float(current_spot))
    if len(closes) < 5:
        return 0.06  # Safe 6.0% fallback during warm-up

    log_rets = []
    for i in range(1, len(closes)):
        log_rets.append(math.log(closes[i] / closes[i - 1]))

    mean_r = sum(log_rets) / len(log_rets)
    var_r = sum((r - mean_r) ** 2 for r in log_rets) / max(1, len(log_rets) - 1)
    sigma_d = math.sqrt(var_r)
    return round(_clamp(sigma_d * math.sqrt(21.0), 0.035, 0.15), 6)


def compute_gaussian_otm_pcr(
    strike_rows,
    spot_close,
    dte,
    trade_date,
    symbol,
    vol_21d=None,
    prior_spots=None,
    default_lot_size=1,
    min_weight_keep=0.002,
):
    """
    Computes Gaussian volatility-scaled Out-of-the-Money (OTM) PCR across
    combined Near + Next option rows (converting OI * Lot Size into shares).

    strike_rows: list of dicts with keys 'strike', 'call_oi', 'put_oi',
                 and optional 'lot_size' (defaults to default_lot_size).
    """
    sym = str(symbol or "").strip().upper()
    d_str = str(trade_date or "").strip()
    spot_val = float(spot_close) if spot_close not in (None, "") else math.nan
    dte_val = int(dte) if dte not in (None, "") else ""
    base_lot = float(default_lot_size) if default_lot_size not in (None, "") and float(default_lot_size) > 0 else 1.0

    if math.isnan(spot_val) or spot_val <= 0 or not strike_rows:
        return {
            "Date": d_str,
            "Symbol": sym,
            "Spot": "" if math.isnan(spot_val) else round(spot_val, 2),
            "DTE": dte_val,
            "Vol_21D": "" if vol_21d is None else vol_21d,
            "Active_OTM_Shares": 0,
            "Weighted_Put_Shares": 0,
            "Weighted_Call_Shares": 0,
            "Put_Share_Pt": "",
            "Logit_Lt": "",
            "Weighted_PCR": "",
            "PCR_All": "",
            "PCR_5pct": "",
            "PCR_10pct": "",
            "Band_OI_10pct": 0,
            "OTM_Strike_JSON": "[]",
        }

    if vol_21d is None or vol_21d == "":
        vol_21d = compute_vol_21d_clamped(prior_spots, spot_val)
    vol_val = _clamp(float(vol_21d), 0.035, 0.15)

    lo5, hi5 = spot_val * 0.95, spot_val * 1.05
    lo10, hi10 = spot_val * 0.90, spot_val * 1.10

    all_c = all_p = 0.0
    c5 = p5 = 0.0
    c10 = p10 = 0.0

    w_put_shares = 0.0
    w_call_shares = 0.0
    snap_entries = []

    for r in strike_rows:
        try:
            k = float(r.get("strike", 0))
            coi = float(r.get("call_oi", 0) or 0)
            poi = float(r.get("put_oi", 0) or 0)
            lot = float(r.get("lot_size", base_lot) or base_lot)
        except (TypeError, ValueError):
            continue
        if math.isnan(k) or k <= 0:
            continue
        coi = 0.0 if (math.isnan(coi) or coi < 0) else coi
        poi = 0.0 if (math.isnan(poi) or poi < 0) else poi
        lot = base_lot if (math.isnan(lot) or lot <= 0) else lot

        all_c += coi
        all_p += poi
        if lo5 <= k <= hi5:
            c5 += coi
            p5 += poi
        if lo10 <= k <= hi10:
            c10 += coi
            p10 += poi

        put_sh = poi * lot
        call_sh = coi * lot

        # OTM filter: Puts K <= Spot, Calls K >= Spot
        otm_put_sh = put_sh if k <= spot_val else 0.0
        otm_call_sh = call_sh if k >= spot_val else 0.0

        z_k = math.log(k / spot_val) / vol_val
        w_k = math.exp(-0.5 * (z_k ** 2))

        if otm_put_sh > 0:
            w_put_shares += otm_put_sh * w_k
        if otm_call_sh > 0:
            w_call_shares += otm_call_sh * w_k

        if w_k >= min_weight_keep and (otm_put_sh > 0 or otm_call_sh > 0):
            snap_entries.append([round(k, 2), int(round(otm_put_sh)), int(round(otm_call_sh))])

    active_otm = w_put_shares + w_call_shares
    if active_otm > 0:
        raw_pt = w_put_shares / active_otm
        clamped_pt = _clamp(raw_pt, 0.01, 0.99)
        logit_lt = round(math.log(clamped_pt / (1.0 - clamped_pt)), 6)
        put_share_pt = round(raw_pt, 6)
    else:
        logit_lt = ""
        put_share_pt = ""

    if w_call_shares > 0:
        w_pcr = round(w_put_shares / w_call_shares, 4)
    elif w_put_shares > 0:
        w_pcr = 5.0
    else:
        w_pcr = ""

    pcr_all = round(all_p / all_c, 4) if all_c > 0 else ""
    pcr_5 = round(p5 / c5, 4) if c5 > 0 else ""
    pcr_10 = round(p10 / c10, 4) if c10 > 0 else ""

    return {
        "Date": d_str,
        "Symbol": sym,
        "Spot": round(spot_val, 2),
        "DTE": dte_val,
        "Vol_21D": round(vol_val, 6),
        "Active_OTM_Shares": int(round(active_otm)),
        "Weighted_Put_Shares": int(round(w_put_shares)),
        "Weighted_Call_Shares": int(round(w_call_shares)),
        "Put_Share_Pt": put_share_pt,
        "Logit_Lt": logit_lt,
        "Weighted_PCR": w_pcr,
        "PCR_All": pcr_all,
        "PCR_5pct": pcr_5,
        "PCR_10pct": pcr_10,
        "Band_OI_10pct": int(round(c10 + p10)),
        "OTM_Strike_JSON": json.dumps(snap_entries, separators=(",", ":")),
    }


def compute_band_pcr_from_strikes(strike_rows, spot_close, dte, trade_date, symbol):
    """Backward-compatible wrapper returning the Gaussian OTM metrics plus legacy keys."""
    return compute_gaussian_otm_pcr(
        strike_rows=strike_rows,
        spot_close=spot_close,
        dte=dte,
        trade_date=trade_date,
        symbol=symbol,
    )


def upsert_and_export_3y_history(
    new_daily_rows,
    data_dir="data",
    lookback_days=750,
    min_active_days=700,
    rolling_sheet_days=55,
    strike_snapshots=None,
):
    os.makedirs(data_dir, exist_ok=True)
    full_3y_path = os.path.join(data_dir, "fno_history_3y.csv")
    roll_win_path = os.path.join(data_dir, f"fno_history_{int(rolling_sheet_days)}d_pcr.csv")
    roll_60d_path = os.path.join(data_dir, "fno_history_60d_pcr.csv")
    latest_path = os.path.join(data_dir, "latest_modified_pcr.csv")

    cols = [
        "Date", "Symbol", "Spot", "DTE", "Vol_21D",
        "Active_OTM_Shares", "Weighted_Put_Shares", "Weighted_Call_Shares",
        "Put_Share_Pt", "Logit_Lt", "Weighted_PCR",
        "PCR_All", "PCR_5pct", "PCR_10pct", "Band_OI_10pct",
    ]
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

    recent_dates = set(all_dates[-int(rolling_sheet_days):])
    roll_rows = [rec for rec in filtered_3y if _parse_date(rec["Date"]) in recent_dates]
    for path_out in (roll_win_path, roll_60d_path):
        with open(path_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(roll_rows)

    latest_dt = max(all_dates) if all_dates else None
    latest_rows = [rec for rec in filtered_3y if _parse_date(rec["Date"]) == latest_dt] if latest_dt else []
    latest_rows.sort(key=lambda x: x["Symbol"])
    with open(latest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(latest_rows)

    return {
        "history_3y": full_3y_path,
        "history_rolling": roll_win_path,
        "history_60d": roll_60d_path,
        "latest": latest_path,
        "eligible_count": len(eligible_syms),
    }
