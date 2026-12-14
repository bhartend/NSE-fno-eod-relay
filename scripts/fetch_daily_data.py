import csv
import io
import math
import os
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
import requests

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from build_modified_pcr_3y import (
    compute_capital_commitment_block2,
    compute_cash_delivery_block4,
    compute_daily_composite_scores,
    compute_gaussian_otm_pcr,
    compute_option_walls_skew_block3,
    compute_shared_volatilities,
    upsert_and_export_3y_history,
)

IST = timezone(timedelta(hours=5, minutes=30))
HISTORY_RETENTION_DAYS = 55
SNAPSHOT_RETENTION_DAYS = 20
DELIV_RETENTION_DAYS = 85

# Map legacy / renamed NSE symbols to their current active symbol
SYMBOL_ALIASES: dict[str, str] = {
    "ICICIPRULI": "ICICILIFE",
    "LTIM": "LTM",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

os.makedirs("data/history", exist_ok=True)
os.makedirs("data/deliv_history", exist_ok=True)

session = requests.Session()
session.headers.update(HEADERS)


def canonical_symbol(sym: str) -> str:
    s = str(sym or "").strip().upper()
    return SYMBOL_ALIASES.get(s, s)


def fetch_url(url, timeout=30):
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 200 and len(r.content) > 200:
            return r.content
    except Exception as e:
        print(f"Fetch error for {url}: {e}")
    return None


def extract_first_csv(zip_bytes):
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return None
            return zf.read(csv_names[0]).decode("utf-8", errors="replace")
    except Exception as e:
        print(f"Zip extract error: {e}")
        return None


def download_fo_bhavcopy(dt):
    ymd = dt.strftime("%Y%m%d")
    url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    raw = fetch_url(url)
    if not raw:
        return None
    return extract_first_csv(raw)


def find_latest_and_history_fo(target_trading_days=DELIV_RETENTION_DAYS):
    now_ist = datetime.now(IST).date()
    valid_dates = []
    latest_csv = None
    latest_ymd = None

    for offset in range(0, 160):
        dt = now_ist - timedelta(days=offset)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        hist_path = f"data/history/fo_{ymd}.csv"

        if os.path.exists(hist_path) and os.path.getsize(hist_path) > 1000:
            valid_dates.append(dt)
            if latest_ymd is None:
                latest_ymd = ymd
                with open(hist_path, "r", encoding="utf-8", errors="replace") as f:
                    latest_csv = f.read()
        else:
            csv_text = download_fo_bhavcopy(dt)
            if csv_text and "FinInstrmTp" in csv_text[:500]:
                with open(hist_path, "w", encoding="utf-8") as f:
                    f.write(csv_text)
                print(f"Saved F&O Bhavcopy for {ymd}")
                valid_dates.append(dt)
                if latest_ymd is None:
                    latest_ymd = ymd
                    latest_csv = csv_text
                time.sleep(0.8)

        if len(valid_dates) >= target_trading_days:
            break

    if not latest_ymd or not latest_csv:
        raise RuntimeError("Could not find any recent NSE F&O Bhavcopy.")

    with open("data/latest_fo_bhavcopy.csv", "w", encoding="utf-8") as f:
        f.write(latest_csv)
    with open("data/last_updated.txt", "w", encoding="utf-8") as f:
        f.write(latest_ymd)

    valid_ymds = sorted([d.strftime("%Y%m%d") for d in valid_dates])
    keep_set = set(valid_ymds[-target_trading_days:])
    for fname in os.listdir("data/history"):
        if fname.startswith("fo_") and fname.endswith(".csv"):
            fymd = fname[3:11]
            if fymd not in keep_set:
                try:
                    os.remove(os.path.join("data/history", fname))
                except OSError:
                    pass

    with open("data/history/available_dates.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(valid_ymds[-target_trading_days:]) + "\n")

    return valid_dates


def _pick_col(col_map, candidates):
    for c in candidates:
        if c.lower() in col_map:
            return col_map[c.lower()]
    return None


def _parse_date_flexible(val):
    s = str(val or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%d-%b-%Y", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s[:11], fmt).date()
        except ValueError:
            continue
    return None


def _load_prior_histories(data_dir="data"):
    spot_by_sym = {}
    fut_by_sym = {}
    mwpl_by_date_sym = {}

    if os.path.isdir(os.path.join(data_dir, "history")):
        for fname in sorted(os.listdir(os.path.join(data_dir, "history"))):
            if fname.startswith("mwpl_") and fname.endswith(".csv"):
                fpath = os.path.join(data_dir, "history", fname)
                with open(fpath, "r", encoding="utf-8", errors="replace", newline="") as f:
                    for r in csv.DictReader(f):
                        dt = str(r.get("Date", "") or "").strip()
                        raw_sym = str(r.get("Symbol", "") or "").strip().upper()
                        try:
                            pct = float(r.get("MWPL_Pct", 0.0) or 0.0)
                        except ValueError:
                            pct = 0.0
                        if dt and raw_sym:
                            for s_key in {raw_sym, canonical_symbol(raw_sym)}:
                                mwpl_by_date_sym[(dt, s_key)] = pct

    full_3y_path = os.path.join(data_dir, "fno_history_3y.csv")
    if os.path.exists(full_3y_path) and os.path.getsize(full_3y_path) > 0:
        with open(full_3y_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                dt = str(row.get("Date", "") or "").strip()
                raw_sym = str(row.get("Symbol", "") or "").strip().upper()
                if not dt or not raw_sym:
                    continue
                try:
                    sp = float(row.get("Spot", "") or 0.0)
                except ValueError:
                    sp = 0.0
                try:
                    f_sh = float(row.get("Fut_OI_Shares", "") or 0.0)
                except ValueError:
                    f_sh = 0.0
                try:
                    dte_v = int(float(row.get("DTE", "") or 15))
                except ValueError:
                    dte_v = 15
                try:
                    otm_sh = float(row.get("Active_OTM_Shares", "") or 0.0)
                except ValueError:
                    otm_sh = 0.0
                try:
                    pw_k = float(row.get("Put_Wall_K", "") or 0.0)
                except ValueError:
                    pw_k = 0.0
                try:
                    cw_k = float(row.get("Call_Wall_K", "") or 0.0)
                except ValueError:
                    cw_k = 0.0

                if sp > 0:
                    for s_key in {raw_sym, canonical_symbol(raw_sym)}:
                        spot_by_sym.setdefault(s_key, []).append((dt, sp))
                        fut_by_sym.setdefault(s_key, []).append({
                            "date": dt,
                            "fut_shares": f_sh,
                            "spot": sp,
                            "dte": dte_v,
                            "roll_pct": 0.0,
                            "near_close": sp,
                            "otm_notional": otm_sh * sp,
                            "put_wall_k": pw_k,
                            "call_wall_k": cw_k,
                            "put_wall_share": None,
                            "call_wall_share": None,
                            "g5_put_wall": None,
                            "g5_call_wall": None,
                            "skew_diff": None,
                            "atm_iv": None,
                        })

    for sym in spot_by_sym:
        dedup_s = {d: v for d, v in spot_by_sym[sym]}
        spot_by_sym[sym] = sorted(dedup_s.items(), key=lambda x: x[0])
    for sym in fut_by_sym:
        dedup_f = {item["date"]: item for item in fut_by_sym[sym]}
        fut_by_sym[sym] = sorted(dedup_f.values(), key=lambda x: x["date"])

    return spot_by_sym, fut_by_sym, mwpl_by_date_sym


def _load_delivery_series_by_sym(data_dir="data", event_dates_by_sym=None):
    """
    Loads cached daily EQ delivery rows from data/deliv_history/deliv_YYYYMMDD.csv
    and tags expiry/event/rebalance flags so Block 4 builds a clean baseline.
    """
    ev_map = event_dates_by_sym or {}
    by_sym = {}
    deliv_dir = os.path.join(data_dir, "deliv_history")
    if not os.path.isdir(deliv_dir):
        return by_sym

    for fname in sorted(os.listdir(deliv_dir)):
        if not (fname.startswith("deliv_") and fname.endswith(".csv")):
            continue
        ymd = fname[6:14]
        fpath = os.path.join(deliv_dir, fname)
        try:
            dt_obj = datetime.strptime(ymd, "%Y%m%d").date()
            next_week = dt_obj + timedelta(days=7)
            is_month_end_thu = (dt_obj.weekday() == 3 and next_week.month != dt_obj.month)
        except ValueError:
            is_month_end_thu = False

        with open(fpath, "r", encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                raw_sym = str(r.get("Symbol", "") or "").strip().upper()
                if not raw_sym:
                    continue
                try:
                    dp = float(r.get("Deliv_Per", 0.0) or 0.0)
                    trd_q = float(r.get("TTL_TRD_QTY", 0.0) or 0.0)
                    deliv_q = float(r.get("DELIV_QTY", 0.0) or 0.0)
                    turn_l = float(r.get("TURNOVER_LACS", 0.0) or 0.0)
                    close_p = float(r.get("Close", 0.0) or 0.0)
                except ValueError:
                    continue

                turnover_val = turn_l * 1e5 if turn_l > 0 else (trd_q * close_p)
                sym_ev_dates = ev_map.get(raw_sym, set()) | ev_map.get(canonical_symbol(raw_sym), set())
                is_evt = ymd in sym_ev_dates

                rec = {
                    "date": ymd,
                    "close": close_p,
                    "deliv_per": dp,
                    "trd_qty": trd_q,
                    "deliv_qty": deliv_q,
                    "turnover": turnover_val,
                    "is_expiry": is_month_end_thu,
                    "is_rebalance": False,
                    "is_event": is_evt,
                }
                for s_key in {raw_sym, canonical_symbol(raw_sym)}:
                    by_sym.setdefault(s_key, []).append(dict(rec))

    for sym in by_sym:
        dedup_d = {item["date"]: item for item in by_sym[sym]}
        by_sym[sym] = sorted(dedup_d.values(), key=lambda x: x["date"])
    return by_sym


def _parse_bhav_grouped(csv_text, dt):
    if not csv_text or len(csv_text) < 200:
        return {}
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        return {}

    col_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    inst_col = _pick_col(col_map, ["FinInstrmTp", "INSTRUMENT", "InstrmTp"])
    sym_col = _pick_col(col_map, ["TckrSymb", "SYMBOL", "Symb"])
    exp_col = _pick_col(col_map, ["XpryDt", "EXPIRY_DT", "ExpiryDt"])
    strk_col = _pick_col(col_map, ["StrkPric", "STRIKE_PR", "StrikePric"])
    opt_col = _pick_col(col_map, ["OptnTp", "OPTION_TYP", "OptTp"])
    oi_col = _pick_col(col_map, ["OpnIntrst", "OPEN_INT", "OI"])
    lot_col = _pick_col(col_map, ["NewBrdLotQty", "MKT_LOT", "LotSize", "LOT_SIZE"])
    und_col = _pick_col(col_map, ["UndrlygPric", "UNDERLYING_VALUE", "SttlmPric", "ClsPric"])
    cls_col = _pick_col(col_map, ["ClsPric", "SETTLE_PR", "SttlmPric"])

    if not all([sym_col, exp_col, strk_col, opt_col, oi_col]):
        return {}

    grouped = {}
    for raw_row in reader:
        inst = str(raw_row.get(inst_col, "") or "").strip().upper() if inst_col else "OPTSTK"
        is_fut = inst in ("STF", "FUT")
        is_opt = inst in ("OPTSTK", "STO", "OPT", "")
        if not is_fut and not is_opt:
            continue

        sym = str(raw_row.get(sym_col, "") or "").strip().upper()
        if not sym:
            continue

        exp_dt = _parse_date_flexible(raw_row.get(exp_col))
        if exp_dt is None or exp_dt < dt:
            continue

        try:
            oi = float(str(raw_row.get(oi_col, "0")).replace(",", "").strip())
        except ValueError:
            continue

        lot_val = 1.0
        if lot_col:
            try:
                lv = float(str(raw_row.get(lot_col, "1")).replace(",", "").strip())
                if lv > 0:
                    lot_val = lv
            except ValueError:
                pass

        spot_val = None
        if und_col:
            try:
                sv = float(str(raw_row.get(und_col, "0")).replace(",", "").strip())
                if sv > 0:
                    spot_val = sv
            except ValueError:
                pass

        settle_close = 0.0
        if cls_col:
            try:
                settle_close = float(str(raw_row.get(cls_col, "0")).replace(",", "").strip())
            except ValueError:
                settle_close = 0.0

        sym_bucket = grouped.setdefault(sym, {"futs": [], "opts": []})
        if is_fut:
            sym_bucket["futs"].append({
                "exp_dt": exp_dt,
                "close": settle_close,
                "oi": max(0.0, oi),
                "lot_size": lot_val,
                "spot": spot_val,
            })
        else:
            opt_tp = str(raw_row.get(opt_col, "") or "").strip().upper()
            if opt_tp not in ("CE", "PE", "C", "P"):
                continue
            try:
                strike = float(str(raw_row.get(strk_col, "0")).replace(",", "").strip())
            except ValueError:
                continue
            sym_bucket["opts"].append({
                "exp_dt": exp_dt,
                "strike": strike,
                "opt_tp": "CE" if opt_tp in ("CE", "C") else "PE",
                "close": settle_close,
                "oi": max(0.0, oi),
                "lot_size": lot_val,
                "spot": spot_val,
            })

    return grouped


def _lookup_series(series_map, sym):
    if sym in series_map and series_map[sym]:
        return series_map[sym]
    alt = canonical_symbol(sym)
    if alt in series_map and series_map[alt]:
        return series_map[alt]
    reverse_alts = [k for k, v in SYMBOL_ALIASES.items() if v == alt]
    for r_sym in reverse_alts:
        if r_sym in series_map and series_map[r_sym]:
            return series_map[r_sym]
    return []


def extract_modified_pcr_rows_from_bhavcopy(
    csv_text,
    dt,
    prior_spots_by_sym=None,
    prior_fut_hist_by_sym=None,
    mwpl_by_date_sym=None,
    prev_5d_grouped=None,
    deliv_series_by_sym=None,
    trading_days_to_event_by_sym=None,
):
    ymd = dt.strftime("%Y%m%d")
    grouped = _parse_bhav_grouped(csv_text, dt)
    if not grouped:
        return {"rows": [], "snapshots": []}

    spot_hist_map = prior_spots_by_sym or {}
    fut_hist_map = prior_fut_hist_by_sym or {}
    mwpl_map = mwpl_by_date_sym or {}
    prev5_map = prev_5d_grouped or {}
    deliv_map = deliv_series_by_sym or {}
    ev_tdays_map = trading_days_to_event_by_sym or {}

    today_spots = {}
    sym_prep = {}

    for sym, recs in grouped.items():
        opt_recs = recs.get("opts", [])
        fut_recs = recs.get("futs", [])
        if not opt_recs:
            continue

        expiries = sorted({r["exp_dt"] for r in opt_recs})
        if not expiries:
            continue
        nearest_exp = expiries[0]
        active_exps = set(expiries[:2])
        active_recs = [r for r in opt_recs if r["exp_dt"] in active_exps]

        spots = [r["spot"] for r in active_recs if r["spot"] and r["spot"] > 0]
        if not spots:
            spots = [r["spot"] for r in fut_recs if r["spot"] and r["spot"] > 0]
        if not spots:
            continue

        spot_close = spots[0]
        today_spots[sym] = spot_close
        dte = (nearest_exp - dt).days

        lot_candidates = [r["lot_size"] for r in active_recs if r["lot_size"] and r["lot_size"] > 1]
        if not lot_candidates:
            lot_candidates = [r["lot_size"] for r in fut_recs if r["lot_size"] and r["lot_size"] > 1]
        default_lot = lot_candidates[0] if lot_candidates else 1.0

        by_strike = {}
        near_opts_list = []
        next_opts_list = []
        next_exp = expiries[1] if len(expiries) >= 2 else None

        for r in active_recs:
            k = r["strike"]
            lot_eff = r["lot_size"] if r["lot_size"] > 0 else default_lot
            if k not in by_strike:
                by_strike[k] = {
                    "strike": k,
                    "call_oi": 0.0,
                    "put_oi": 0.0,
                    "lot_size": lot_eff,
                }
            if r["opt_tp"] == "CE":
                by_strike[k]["call_oi"] += r["oi"]
            else:
                by_strike[k]["put_oi"] += r["oi"]

            opt_item = {
                "strike": k,
                "opt_tp": r["opt_tp"],
                "oi": r["oi"],
                "close": r.get("close", 0.0),
                "lot_size": lot_eff,
            }
            if r["exp_dt"] == nearest_exp:
                near_opts_list.append(opt_item)
            elif next_exp and r["exp_dt"] == next_exp:
                next_opts_list.append(opt_item)

        sym_prep[sym] = {
            "spot_close": spot_close,
            "dte": dte,
            "default_lot": default_lot,
            "by_strike": by_strike,
            "fut_recs": fut_recs,
            "near_opts": near_opts_list,
            "next_opts": next_opts_list,
        }

    shared_vols = compute_shared_volatilities(spot_hist_map, today_spots)

    out_rows = []
    out_snaps = []
    raw_metrics_for_comp = []

    for sym, prep in sorted(sym_prep.items()):
        spot_close = prep["spot_close"]
        dte = prep["dte"]
        default_lot = prep["default_lot"]
        vol_info = shared_vols.get(sym) or shared_vols.get(canonical_symbol(sym)) or {
            "sigma_d": 0.015, "sigma_h": 0.068, "zr_20": 0.0
        }
        sigma_d = vol_info["sigma_d"]
        sigma_h = vol_info["sigma_h"]

        prior_spot_pairs = [(d_p, sp) for d_p, sp in _lookup_series(spot_hist_map, sym) if d_p < ymd]
        prior_spots = [sp for _, sp in prior_spot_pairs][-20:]
        spot_5d_ago = prior_spot_pairs[-5][1] if len(prior_spot_pairs) >= 5 else (prior_spot_pairs[0][1] if prior_spot_pairs else spot_close)

        metrics = compute_gaussian_otm_pcr(
            strike_rows=list(prep["by_strike"].values()),
            spot_close=spot_close,
            dte=dte,
            trade_date=ymd,
            symbol=sym,
            prior_spots=prior_spots,
            default_lot_size=default_lot,
            shared_sigma_h=sigma_h,
        )

        futs_sorted = sorted(prep["fut_recs"], key=lambda x: x["exp_dt"])
        fut_shares_total = sum(
            f["oi"] * (f["lot_size"] if f["lot_size"] > 0 else default_lot)
            for f in futs_sorted
        )
        near_f = futs_sorted[0] if len(futs_sorted) >= 1 else None
        next_f = futs_sorted[1] if len(futs_sorted) >= 2 else None
        next_fut_shares = (
            next_f["oi"] * (next_f["lot_size"] if next_f["lot_size"] > 0 else default_lot)
            if next_f else 0.0
        )
        roll_pct_today = (next_fut_shares / fut_shares_total) if fut_shares_total > 0 else 0.0

        mwpl_val = float(
            mwpl_map.get((ymd, sym))
            or mwpl_map.get((ymd, canonical_symbol(sym)))
            or 0.0
        )
        prior_fut_recs = [r for r in _lookup_series(fut_hist_map, sym) if str(r.get("date", "")) < ymd][-55:]
        prior_otm_not = [
            float(r.get("otm_notional", 0.0) or 0.0)
            for r in prior_fut_recs
            if float(r.get("otm_notional", 0.0) or 0.0) > 0
        ]
        otm_notional_today = float(metrics["Active_OTM_Shares"]) * spot_close

        cap2 = compute_capital_commitment_block2(
            fut_shares_today=fut_shares_total,
            spot_today=spot_close,
            dte=dte,
            mwpl_pct=mwpl_val,
            near_fut_close=(near_f["close"] if near_f else spot_close),
            next_fut_close=(next_f["close"] if next_f else (near_f["close"] if near_f else spot_close)),
            next_fut_shares=next_fut_shares,
            prior_55d_records=prior_fut_recs,
            active_otm_notional_today=otm_notional_today,
            prior_55d_otm_notionals=prior_otm_not,
            shared_sigma_d=sigma_d,
        )

        prev_rec = prior_fut_recs[-1] if prior_fut_recs else {}
        prev5_sym = prev5_map.get(sym) or prev5_map.get(canonical_symbol(sym)) or {}
        prev5_near = [
            {
                "strike": r["strike"],
                "opt_tp": r["opt_tp"],
                "oi": r["oi"],
                "lot_size": r["lot_size"] if r["lot_size"] > 0 else default_lot,
            }
            for r in prev5_sym.get("opts", [])
        ]

        block3 = compute_option_walls_skew_block3(
            near_opts=prep["near_opts"],
            next_opts=prep["next_opts"],
            spot_today=spot_close,
            dte=dte,
            shared_sigma_h=sigma_h,
            zr_20=cap2["ZR_20D"],
            prior_55d_records=prior_fut_recs,
            prev_day_put_wall=prev_rec.get("put_wall_k"),
            prev_day_call_wall=prev_rec.get("call_wall_k"),
            prev_5d_near_opts=prev5_near,
            prev_5d_next_opts=[],
            liq_ratio_55d=cap2["Liq_Ratio_55D"],
            active_otm_notional_today=otm_notional_today,
            prior_55d_otm_notionals=prior_otm_not,
        )

        deliv_hist_sym = [r for r in _lookup_series(deliv_map, sym) if str(r.get("date", "")) <= ymd][-65:]
        ev_sym_dates = ev_tdays_map.get(sym) or ev_tdays_map.get(canonical_symbol(sym))
        if not deliv_hist_sym or deliv_hist_sym[-1]["date"] != ymd:
            deliv_hist_sym.append({
                "date": ymd,
                "close": spot_close,
                "deliv_per": 0.0,
                "trd_qty": 0.0,
                "deliv_qty": 0.0,
                "turnover": 0.0,
                "is_expiry": (dte <= 1),
                "is_rebalance": False,
                "is_event": (ymd in ev_sym_dates if isinstance(ev_sym_dates, (set, dict)) else False),
            })
        elif dte <= 1:
            deliv_hist_sym[-1]["is_expiry"] = True

        block4 = compute_cash_delivery_block4(
            deliv_history_rows=deliv_hist_sym,
            spot_today=spot_close,
            spot_5d_ago=spot_5d_ago,
            shared_sigma_d=sigma_d,
            z_excess_basis=cap2["Z_Excess_Basis"],
            fut_z_5d=cap2["Z_5D"],
            allow_low_deliv_down_bonus=True,
            exclude_events_from_baseline=True,
        )

        pcr_score_est = 50.0 + 25.0 * max(-2.0, min(2.0, metrics["Logit_Lt"]))
        raw_item = {
            "Symbol": sym,
            "PCR_Score": pcr_score_est,
            "ZR_20D": cap2["ZR_20D"],
            "Skew_Diff_Est": block3["Skew_Diff_Est"] or 0.0,
            "Capital_Commitment_Score": cap2["Capital_Commitment_Score"],
            "Block3_Score": block3["Block3_Score"],
            "Block4_Score": block4["Block4_Score"],
            "Penalty_P": cap2["Penalty_P"],
            "Ban_Flag": cap2["Ban_Flag"],
            "Thin_IV_Flag": block3["Thin_IV_Flag"],
            "No_Deliv_Flag": block4["No_Deliv_Flag"],
            "Arb_Risk_Flag": block4["Arb_Risk_Flag"],
        }
        raw_metrics_for_comp.append(raw_item)

        row_clean = {k: v for k, v in metrics.items() if k != "OTM_Strike_JSON"}
        row_clean.update({
            "Fut_OI_Shares": cap2["Fut_OI_Shares"],
            "Capital_Commitment_Score": cap2["Capital_Commitment_Score"],
            "Unwinding_Penalty": cap2["Unwinding_Penalty"],
            "Penalty_P": cap2["Penalty_P"],
            "Penalty_R": cap2["Penalty_R"],
            "Lambda_Damper": cap2["Lambda_Damper"],
            "Ban_Flag": cap2["Ban_Flag"],
            "Put_Wall_K": block3["Put_Wall_K"],
            "Call_Wall_K": block3["Call_Wall_K"],
            "D_Put_Sigma": block3["D_Put_Sigma"],
            "D_Call_Sigma": block3["D_Call_Sigma"],
            "Comp_A_PutFloor": block3["Comp_A_PutFloor"],
            "Comp_B_CallRoom": block3["Comp_B_CallRoom"],
            "Comp_C_Skew": block3["Comp_C_Skew"],
            "Block3_Score": block3["Block3_Score"],
            "Deliv_5D_VW": block4["Deliv_5D_VW"],
            "Deliv_Z": block4["Deliv_Z"],
            "Dir_5D": block4["Dir_5D"],
            "Lambda4_Damper": block4["Lambda4_Damper"],
            "Block4_Score": block4["Block4_Score"],
            "Composite_Score": 50.0,
            "Flags": "",
            "_b3_aux": block3,
            "_roll_pct": round(roll_pct_today, 4),
            "_near_close": round(float(near_f["close"]) if near_f and near_f["close"] > 0 else spot_close, 2),
        })
        out_rows.append(row_clean)

        out_snaps.append({
            "Date": ymd,
            "Symbol": sym,
            "Spot_Close": metrics["Spot"],
            "Vol_21D": metrics["Vol_21D"],
            "OTM_Strike_JSON": metrics["OTM_Strike_JSON"],
        })

    tdays_ev_lookup = {}
    for s_key, val in ev_tdays_map.items():
        if isinstance(val, (int, float)):
            tdays_ev_lookup[s_key] = int(val)

    comp_map = compute_daily_composite_scores(
        raw_metrics_for_comp,
        wall_test_passed=False,
        days_to_event_by_sym=tdays_ev_lookup,
    )
    final_rows = []
    for r in out_rows:
        sym = r["Symbol"]
        c_res = comp_map.get(sym) or comp_map.get(canonical_symbol(sym)) or {}
        r["Composite_Score"] = c_res.get("Composite_Score", 50.0)
        r["Flags"] = c_res.get("Flags", "")
        final_rows.append(r)

    return {"rows": final_rows, "snapshots": out_snaps}


def _write_fno_lifecycle_audit(active_syms: set[str], latest_ymd: str):
    """
    Logs ACTIVE, NEW_FNO, and EXITED_FNO symbols without deleting historical rows.
    """
    prev_syms: set[str] = set()
    hist_3y_path = "data/fno_history_3y.csv"
    if os.path.exists(hist_3y_path) and os.path.getsize(hist_3y_path) > 0:
        with open(hist_3y_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                dt_s = str(r.get("Date", "") or "").strip()
                s_s = str(r.get("Symbol", "") or "").strip().upper()
                if dt_s and dt_s < latest_ymd and s_s:
                    prev_syms.add(s_s)

    active_canons = {canonical_symbol(s) for s in active_syms}
    prev_canons = {canonical_symbol(s) for s in prev_syms}

    new_syms = sorted(
        s for s in active_syms
        if prev_syms and (s not in prev_syms) and (canonical_symbol(s) not in prev_canons)
    )
    exited_syms = sorted(
        s for s in prev_syms
        if prev_syms and (s not in active_syms) and (canonical_symbol(s) not in active_canons)
    )

    audit_path = "data/fno_lifecycle_status.csv"
    rows = [["Date", "Symbol", "Canonical_Symbol", "Status"]]
    for s in sorted(active_syms):
        st = "NEW_FNO" if s in new_syms else "ACTIVE"
        rows.append([latest_ymd, s, canonical_symbol(s), st])
    for s in exited_syms:
        rows.append([latest_ymd, s, canonical_symbol(s), "EXITED_FNO"])

    with open(audit_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    print(
        f"Lifecycle audit ({latest_ymd}): {len(active_syms)} active "
        f"({len(new_syms)} new), {len(exited_syms)} exited_fno"
    )


def update_modified_pcr_history(valid_dates, deliv_series_by_sym=None, trading_days_to_event_by_sym=None):
    collected_rows = []
    collected_snaps = []
    spot_series, fut_series, mwpl_map = _load_prior_histories("data")
    sorted_dates = sorted(valid_dates)
    grouped_by_ymd = {}

    for dt in sorted_dates:
        ymd = dt.strftime("%Y%m%d")
        hist_path = f"data/history/fo_{ymd}.csv"
        csv_text = None
        if os.path.exists(hist_path) and os.path.getsize(hist_path) > 1000:
            with open(hist_path, "r", encoding="utf-8", errors="replace") as f:
                csv_text = f.read()
        elif ymd == datetime.now(IST).strftime("%Y%m%d") and os.path.exists("data/latest_fo_bhavcopy.csv"):
            with open("data/latest_fo_bhavcopy.csv", "r", encoding="utf-8", errors="replace") as f:
                csv_text = f.read()

        if csv_text:
            grouped_by_ymd[ymd] = _parse_bhav_grouped(csv_text, dt)
            ref_idx = max(0, len(grouped_by_ymd) - 6)
            ref_ymds = sorted(grouped_by_ymd.keys())
            prev5_grp = grouped_by_ymd[ref_ymds[ref_idx]] if len(ref_ymds) > 5 else {}

            extracted = extract_modified_pcr_rows_from_bhavcopy(
                csv_text,
                dt,
                prior_spots_by_sym=spot_series,
                prior_fut_hist_by_sym=fut_series,
                mwpl_by_date_sym=mwpl_map,
                prev_5d_grouped=prev5_grp,
                deliv_series_by_sym=deliv_series_by_sym,
                trading_days_to_event_by_sym=trading_days_to_event_by_sym,
            )
            day_rows = extracted.get("rows", [])
            day_snaps = extracted.get("snapshots", [])

            clean_day_rows = []
            for r in day_rows:
                b3_aux = r.pop("_b3_aux", {})
                roll_pct_val = float(r.pop("_roll_pct", 0.0) or 0.0)
                near_close_val = r.pop("_near_close", None)
                clean_day_rows.append(r)

                sym = r.get("Symbol")
                sp = r.get("Spot")
                f_sh = r.get("Fut_OI_Shares")
                otm_sh = r.get("Active_OTM_Shares")
                dte_v = r.get("DTE")
                if sym and sp not in ("", None):
                    try:
                        val = float(sp)
                        if val > 0:
                            s_list = spot_series.setdefault(sym, [])
                            if not any(d == ymd for d, _ in s_list):
                                s_list.append((ymd, val))
                                s_list.sort(key=lambda x: x[0])

                            f_list = fut_series.setdefault(sym, [])
                            if not any(item["date"] == ymd for item in f_list):
                                f_list.append({
                                    "date": ymd,
                                    "fut_shares": float(f_sh or 0.0),
                                    "spot": val,
                                    "dte": int(dte_v or 15),
                                    "roll_pct": roll_pct_val,
                                    "near_close": float(near_close_val) if near_close_val else val,
                                    "otm_notional": float(otm_sh or 0.0) * val,
                                    "put_wall_k": float(r.get("Put_Wall_K") or 0.0),
                                    "call_wall_k": float(r.get("Call_Wall_K") or 0.0),
                                    "put_wall_share": b3_aux.get("Put_Wall_Share"),
                                    "call_wall_share": b3_aux.get("Call_Wall_Share"),
                                    "g5_put_wall": b3_aux.get("G5_Put_Wall"),
                                    "g5_call_wall": b3_aux.get("G5_Call_Wall"),
                                    "skew_diff": b3_aux.get("Skew_Diff_Est"),
                                    "atm_iv": b3_aux.get("ATM_IV_Est"),
                                })
                                f_list.sort(key=lambda x: x["date"])
                    except ValueError:
                        pass

            collected_rows.extend(clean_day_rows)
            collected_snaps.extend(day_snaps)

    if not collected_rows:
        print("Warning: No option chain rows found to update Modified PCR history.")
        return

    latest_ymd = sorted_dates[-1].strftime("%Y%m%d")
    active_latest = {
        str(r.get("Symbol", "")).strip().upper()
        for r in collected_rows
        if str(r.get("Date", "")).strip() == latest_ymd and r.get("Symbol")
    }
    if active_latest:
        _write_fno_lifecycle_audit(active_latest, latest_ymd)

    if collected_snaps:
        try:
            from backfill_modified_pcr_3y import write_rolling_strike_snapshots
            write_rolling_strike_snapshots(collected_snaps, data_dir="data", keep_days=SNAPSHOT_RETENTION_DAYS)
        except Exception as e:
            print(f"Snapshot writer skipped ({e}); continuing history export.")

    res = upsert_and_export_3y_history(
        new_daily_rows=collected_rows,
        data_dir="data",
        lookback_days=750,
        min_active_days=700,
        rolling_sheet_days=HISTORY_RETENTION_DAYS,
        strike_snapshots=collected_snaps,
    )
    print(
        f"Updated Blocks 1-4 files (eligible 3Y F&O symbols: {res['eligible_count']}): "
        f"{res['history_3y']}, {res['history_rolling']}, {res['latest']}"
    )


def download_mwpl(valid_dates):
    latest_saved = False
    keep_set = {d.strftime("%Y%m%d") for d in valid_dates[:25]}

    for dt in valid_dates[:25]:
        ymd = dt.strftime("%Y%m%d")
        dmy = dt.strftime("%d%m%Y")
        hist_path = f"data/history/mwpl_{ymd}.csv"

        if os.path.exists(hist_path) and os.path.getsize(hist_path) > 500:
            if not latest_saved:
                with open(hist_path, "r", encoding="utf-8", errors="replace") as f:
                    latest_content = f.read()
                with open("data/latest_mwpl.csv", "w", encoding="utf-8") as f:
                    f.write(latest_content)
                latest_saved = True
            continue

        url = f"https://nsearchives.nseindia.com/archives/nsccl/mwpl/combineoi_{dmy}.zip"
        raw = fetch_url(url)
        if not raw:
            continue
        csv_text = extract_first_csv(raw)
        if not csv_text:
            continue

        reader = csv.reader(io.StringIO(csv_text))
        rows = list(reader)
        if len(rows) < 2:
            continue

        hdr = [h.strip().lower() for h in rows[0]]
        sym_i = next((i for i, h in enumerate(hdr) if "nse symbol" in h or h == "symbol"), 2)
        mwpl_i = next((i for i, h in enumerate(hdr) if "mwpl" in h), 3)
        oi_i = next((i for i, h in enumerate(hdr) if "open interest" in h), 4)
        isin_i = next((i for i, h in enumerate(hdr) if "isin" in h), 1)

        out_rows = [["Date", "ISIN", "Symbol", "MWPL", "OpenInterest", "MWPL_Pct"]]
        for r in rows[1:]:
            if len(r) <= max(sym_i, mwpl_i, oi_i):
                continue
            sym = r[sym_i].strip()
            isin = r[isin_i].strip() if len(r) > isin_i else ""
            try:
                mwpl_val = float(r[mwpl_i].replace(",", "").strip())
                oi_val = float(r[oi_i].replace(",", "").strip())
            except ValueError:
                continue
            if not sym or mwpl_val <= 0:
                continue
            pct = round((oi_val / mwpl_val) * 100.0, 2)
            out_rows.append([ymd, isin, sym, mwpl_val, oi_val, pct])

        if len(out_rows) > 10:
            with open(hist_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(out_rows)
            print(f"Saved MWPL history for {ymd} ({len(out_rows)-1} stocks)")
            if not latest_saved:
                with open("data/latest_mwpl.csv", "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows(out_rows)
                latest_saved = True
            time.sleep(0.6)

    for fname in os.listdir("data/history"):
        if fname.startswith("mwpl_") and fname.endswith(".csv"):
            fymd = fname[5:13]
            if fymd not in keep_set:
                try:
                    os.remove(os.path.join("data/history", fname))
                except OSError:
                    pass

    if not latest_saved:
        print("Warning: Could not download real MWPL file.")


def download_fii_macro(valid_dates):
    hist_path = "data/latest_fii_macro_history.csv"
    hist_by_date = {}
    if os.path.exists(hist_path) and os.path.getsize(hist_path) > 50:
        with open(hist_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                dt_s = str(r.get("Date", "") or "").strip()
                if dt_s:
                    hist_by_date[dt_s] = r

    for dt in valid_dates[:10]:
        ymd = dt.strftime("%Y%m%d")
        if ymd in hist_by_date:
            continue
        dmy = dt.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{dmy}.csv"
        raw = fetch_url(url)
        if not raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        start_idx = next((i for i, ln in enumerate(lines) if "Client Type" in ln), None)
        if start_idx is None:
            continue
        reader = csv.DictReader(lines[start_idx:])
        for r in reader:
            ctype = (r.get("Client Type") or "").strip().upper()
            if ctype == "FII":
                def num(k):
                    try:
                        return float(str(r.get(k, "0")).replace(",", "").strip())
                    except ValueError:
                        return 0.0
                idx_long = num("Future Index Long")
                idx_short = num("Future Index Short")
                stk_long = num("Future Stock Long")
                stk_short = num("Future Stock Short")
                tot_idx = idx_long + idx_short
                long_pct = round((idx_long / tot_idx) * 100.0, 2) if tot_idx > 0 else 50.0
                hist_by_date[ymd] = {
                    "Date": ymd,
                    "Idx_Fut_Long": idx_long,
                    "Idx_Fut_Short": idx_short,
                    "Idx_Fut_Net": idx_long - idx_short,
                    "Idx_Fut_Long_Pct": long_pct,
                    "Stk_Fut_Net": stk_long - stk_short,
                }
                break
        time.sleep(0.4)

    ordered_dates = sorted(hist_by_date.keys())[-55:]
    trimmed = [hist_by_date[d] for d in ordered_dates]
    if not trimmed:
        print("Warning: Could not download Participant OI.")
        return

    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["Date", "Idx_Fut_Long", "Idx_Fut_Short", "Idx_Fut_Net", "Idx_Fut_Long_Pct", "Stk_Fut_Net"],
        )
        w.writeheader()
        w.writerows(trimmed)

    cur = trimmed[-1]
    prior_pcts = [float(x["Idx_Fut_Long_Pct"]) for x in trimmed[:-1] if x.get("Idx_Fut_Long_Pct") not in ("", None)]
    cur_pct = float(cur["Idx_Fut_Long_Pct"])
    if len(prior_pcts) >= 5:
        mu_p = sum(prior_pcts) / len(prior_pcts)
        var_p = sum((v - mu_p) ** 2 for v in prior_pcts) / (len(prior_pcts) - 1)
        sd_p = math.sqrt(max(0.0, var_p))
        z_fii_long = max(-3.0, min(3.0, (cur_pct - mu_p) / sd_p)) if sd_p > 1e-6 else 0.0
    else:
        z_fii_long = 0.0

    stk_5d_sum = sum(float(x.get("Stk_Fut_Net", 0.0) or 0.0) for x in trimmed[-5:])

    out = [
        ["Date", "FII_Idx_Long_Pct", "FII_Idx_Long_Z_55D", "FII_Stk_Fut_Net_5D_Sum", "FII_Idx_Fut_Net"],
        [cur["Date"], cur_pct, round(z_fii_long, 2), round(stk_5d_sum, 0), cur["Idx_Fut_Net"]],
    ]
    with open("data/latest_fii_macro.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)
    print(f"Saved FII Macro Regime Banner feed for {cur['Date']} (Z={round(z_fii_long, 2)})")


def download_cash_delivery(valid_dates):
    target_dates = valid_dates[:DELIV_RETENTION_DAYS]
    by_symbol = {}

    for dt in target_dates:
        ymd = dt.strftime("%Y%m%d")
        dmy = dt.strftime("%d%m%Y")
        cache_path = f"data/deliv_history/deliv_{ymd}.csv"

        csv_text = None
        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 500:
            with open(cache_path, "r", encoding="utf-8", errors="replace") as f:
                csv_text = f.read()
        else:
            url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
            raw = fetch_url(url)
            if raw:
                text = raw.decode("utf-8", errors="replace")
                if "SYMBOL" in text[:300] and "DELIV_PER" in text[:300]:
                    csv_text = text
                    time.sleep(0.5)

        if not csv_text:
            continue

        reader = csv.DictReader(io.StringIO(csv_text))
        day_rows = [["Symbol", "Close", "TTL_TRD_QTY", "DELIV_QTY", "Deliv_Per", "TURNOVER_LACS"]]
        for r in reader:
            cleaned = {k.strip(): (v.strip() if v else "") for k, v in r.items() if k}
            if cleaned.get("SERIES") != "EQ":
                continue
            sym = cleaned.get("SYMBOL", "").strip().upper()
            if not sym:
                continue
            try:
                close = float(cleaned.get("CLOSE_PRICE", "0") or 0.0)
                trd_q = float(cleaned.get("TTL_TRD_QNTY", cleaned.get("TTL_TRD_QTY", "0")).replace(",", "") or 0.0)
                deliv_q = float(cleaned.get("DELIV_QTY", "0").replace(",", "") or 0.0)
                dp = float(cleaned.get("DELIV_PER", "0") or 0.0)
                turn_l = float(cleaned.get("TURNOVER_LACS", "0").replace(",", "") or 0.0)
            except ValueError:
                continue

            day_rows.append([sym, round(close, 2), int(round(trd_q)), int(round(deliv_q)), round(dp, 2), round(turn_l, 2)])
            canon_sym = canonical_symbol(sym)
            by_symbol.setdefault(canon_sym, {})[ymd] = (close, dp)

        if not os.path.exists(cache_path) and len(day_rows) > 10:
            with open(cache_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(day_rows)

    keep = {d.strftime("%Y%m%d") for d in target_dates}
    for fname in os.listdir("data/deliv_history"):
        if fname.startswith("deliv_") and fname.endswith(".csv"):
            if fname[6:14] not in keep:
                try:
                    os.remove(os.path.join("data/deliv_history", fname))
                except OSError:
                    pass

    out = [["Symbol", "Cash_Close", "Deliv_Pct_1D", "Deliv_Pct_5D_Avg", "Deliv_Pct_20D_Avg", "Deliv_5D_vs_20D"]]
    for sym in sorted(by_symbol.keys()):
        pts = sorted(by_symbol[sym].items(), key=lambda x: x[0], reverse=True)
        latest_close = pts[0][1][0]
        d1 = pts[0][1][1]
        d5_vals = [x[1][1] for x in pts[:5]]
        d20_vals = [x[1][1] for x in pts[:20]]
        d5 = sum(d5_vals) / len(d5_vals) if d5_vals else 0.0
        d20 = sum(d20_vals) / len(d20_vals) if d20_vals else 0.0
        diff = d5 - d20
        out.append([sym, round(latest_close, 2), round(d1, 2), round(d5, 2), round(d20, 2), round(diff, 2)])

    with open("data/latest_delivery.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)
    print(f"Saved Cash Delivery % ({len(target_dates)}d window) for {len(out)-1} EQ stocks")


def download_upcoming_events(valid_dates=None):
    today = datetime.now(IST).date()
    end_dt = today + timedelta(days=14)
    from_str = today.strftime("%d-%m-%Y")
    to_str = end_dt.strftime("%d-%m-%Y")
    out = [["Symbol", "Meeting_Date", "Trading_Days_Away", "Purpose"]]
    tdays_by_sym = {}
    ev_dates_by_sym = {}

    trading_set = {d for d in (valid_dates or []) if d >= today}

    try:
        session.get("https://www.nseindia.com/companies-listing/corporate-filings-board-meetings", timeout=15)
        time.sleep(1.0)
        api_url = f"https://www.nseindia.com/api/corporate-board-meetings?index=equities&from_date={from_str}&to_date={to_str}"
        r = session.get(api_url, timeout=20)
        if r.status_code == 200:
            items = r.json()
            seen = set()
            for item in items:
                sym = str(item.get("bm_symbol", "")).strip().upper()
                mdate_str = str(item.get("bm_date", "")).strip()
                purpose = str(item.get("bm_purpose", "")).strip()
                if not sym or not mdate_str:
                    continue
                try:
                    mdt = datetime.strptime(mdate_str, "%d-%b-%Y").date()
                except ValueError:
                    continue
                if mdt < today or mdt > end_dt:
                    continue

                if trading_set:
                    td_away = sum(1 for d_t in trading_set if today < d_t <= mdt)
                else:
                    cur_d = today + timedelta(days=1)
                    td_away = 0
                    while cur_d <= mdt:
                        if cur_d.weekday() < 5:
                            td_away += 1
                        cur_d += timedelta(days=1)

                if 0 <= td_away <= 5 and (sym, mdate_str) not in seen:
                    seen.add((sym, mdate_str))
                    out.append([sym, mdt.strftime("%Y-%m-%d"), td_away, purpose[:80]])
                    tdays_by_sym[sym] = min(tdays_by_sym.get(sym, td_away), td_away)

                ev_dates_by_sym.setdefault(sym, set()).add(mdt.strftime("%Y%m%d"))
            print(f"Saved {len(out)-1} upcoming board meetings/events (<= 5 trading days)")
        else:
            print(f"NSE Board Meetings API returned {r.status_code}; writing empty events file.")
    except Exception as e:
        print(f"Events fetch skipped ({e}); writing empty events file.")

    with open("data/latest_events.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)

    return tdays_by_sym, ev_dates_by_sym


if __name__ == "__main__":
    dates = find_latest_and_history_fo(target_trading_days=DELIV_RETENTION_DAYS)
    download_cash_delivery(dates)
    tdays_ev, ev_dates = download_upcoming_events(dates)
    deliv_series = _load_delivery_series_by_sym("data", event_dates_by_sym=ev_dates)
    update_modified_pcr_history(dates, deliv_series_by_sym=deliv_series, trading_days_to_event_by_sym=tdays_ev)
    download_mwpl(dates)
    download_fii_macro(dates)
    try:
        import update_classification
        update_classification.main()
    except Exception as e:
        print(f"Classification refresh note: {e}")
    print("All daily NSE EOD feeds (Blocks 1-4 + Macro Banner) updated successfully.")
