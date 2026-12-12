import csv
import json
import math
import os
from datetime import datetime


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _stdev(vals, ddof=1):
    n = len(vals)
    if n <= ddof:
        return 0.0
    m = _mean(vals)
    var = sum((x - m) ** 2 for x in vals) / (n - ddof)
    return math.sqrt(max(0.0, var))


def _percentile_rank(series_vals, current_val):
    clean = [float(v) for v in series_vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return 0.5
    if len(clean) == 1:
        return 1.0 if current_val >= clean[0] else 0.0
    leq = sum(1 for v in clean if v <= current_val)
    return _clamp(leq / len(clean), 0.0, 1.0)


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ramp_reward(z):
    """s(z) = clip(z / 2, 0, 1)"""
    return _clamp(z / 2.0, 0.0, 1.0)


def _ramp_penalty(z):
    """u(z) = clip(-z / 2, 0, 1)"""
    return _clamp(-z / 2.0, 0.0, 1.0)


def compute_clamped_vol_21d(prior_spots, current_spot):
    """21D realized log-return volatility clamped to [3.5%, 15.0%]."""
    closes = [float(s) for s in (prior_spots or []) if s and float(s) > 0][-20:]
    if current_spot and float(current_spot) > 0:
        closes.append(float(current_spot))
    if len(closes) < 5:
        return 0.06
    log_rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0]
    if len(log_rets) < 4:
        return 0.06
    sigma_d = _stdev(log_rets, ddof=1)
    sigma_21 = sigma_d * math.sqrt(21.0)
    return _clamp(sigma_21, 0.035, 0.15)


def compute_gaussian_otm_pcr(
    strike_rows,
    spot_close,
    dte,
    trade_date,
    symbol,
    prior_spots=None,
    default_lot_size=1.0,
):
    """
    Computes volatility-scaled Gaussian distance-weighted OTM option metrics
    across Near + Next expiries in shares.
    """
    spot = float(spot_close or 0.0)
    vol_21d = compute_clamped_vol_21d(prior_spots, spot)

    if spot <= 0.0 or not strike_rows:
        return {
            "Date": trade_date,
            "Symbol": symbol,
            "Spot": round(spot, 2),
            "DTE": int(dte or 0),
            "Vol_21D": round(vol_21d, 4),
            "Active_OTM_Shares": 0,
            "Weighted_Put_Shares": 0,
            "Weighted_Call_Shares": 0,
            "Put_Share_Pt": 0.5,
            "Logit_Lt": 0.0,
            "Weighted_PCR": 1.0,
            "OTM_Strike_JSON": "[]",
        }

    w_put = 0.0
    w_call = 0.0
    snap_entries = []

    for r in strike_rows:
        k = float(r.get("strike", 0.0) or 0.0)
        if k <= 0.0:
            continue
        lot = float(r.get("lot_size", default_lot_size) or default_lot_size or 1.0)
        if lot <= 0.0:
            lot = 1.0

        c_oi = float(r.get("call_oi", 0.0) or 0.0)
        p_oi = float(r.get("put_oi", 0.0) or 0.0)

        if "call_shares" in r and r["call_shares"] is not None:
            c_sh = max(0.0, float(r["call_shares"]))
        else:
            c_sh = max(0.0, c_oi * lot)

        if "put_shares" in r and r["put_shares"] is not None:
            p_sh = max(0.0, float(r["put_shares"]))
        else:
            p_sh = max(0.0, p_oi * lot)

        z_k = math.log(k / spot) / vol_21d
        w_k = math.exp(-0.5 * (z_k ** 2))

        otm_put_sh = p_sh if k <= spot else 0.0
        otm_call_sh = c_sh if k >= spot else 0.0

        if otm_put_sh > 0.0:
            w_put += otm_put_sh * w_k
        if otm_call_sh > 0.0:
            w_call += otm_call_sh * w_k

        if w_k >= 0.002 and (otm_put_sh > 0.0 or otm_call_sh > 0.0):
            snap_entries.append([round(k, 2), int(round(otm_put_sh)), int(round(otm_call_sh))])

    active_otm = w_put + w_call
    raw_pt = (w_put / active_otm) if active_otm > 0.0 else 0.5
    clamped_pt = _clamp(raw_pt, 0.01, 0.99)
    logit_lt = math.log(clamped_pt / (1.0 - clamped_pt))
    w_pcr = (w_put / w_call) if w_call > 0.0 else (5.0 if w_put > 0.0 else 1.0)

    return {
        "Date": trade_date,
        "Symbol": symbol,
        "Spot": round(spot, 2),
        "DTE": int(dte or 0),
        "Vol_21D": round(vol_21d, 4),
        "Active_OTM_Shares": int(round(active_otm)),
        "Weighted_Put_Shares": int(round(w_put)),
        "Weighted_Call_Shares": int(round(w_call)),
        "Put_Share_Pt": round(raw_pt, 4),
        "Logit_Lt": round(logit_lt, 4),
        "Weighted_PCR": round(w_pcr, 2),
        "OTM_Strike_JSON": json.dumps(snap_entries, separators=(",", ":")),
    }


def compute_capital_commitment_block2(
    fut_shares_today,
    spot_today,
    dte,
    mwpl_pct=0.0,
    near_fut_close=0.0,
    next_fut_close=0.0,
    next_fut_shares=0.0,
    prior_55d_records=None,
    active_otm_notional_today=0.0,
    prior_55d_otm_notionals=None,
    risk_free_rate=0.065,
    div_yield=0.012,
):
    """
    Block 2: Capital Commitment (0-100 scale around neutral 50)
    - F_t: total futures OI in shares across Near + Next + Far
    - g_h = ln(F_t / F_{t-h}), r_h = ln(S_t / S_{t-h}) for h in (1, 5, 20)
    - Stock-relative z-scores from prior 55 trading days (excluding today)
    - Comp A (0-90): Level (0-30) + Growth (0-60)
    - Comp B (0-10): Neutral 5 outside DTE <= 7; inside DTE <= 7 rollover %ile + fair-carry basis z
    - Comp C (0 to -35): OI contraction penalty P (up to 25) + price-down regime R (up to 10 when |Z5| > 0.5)
    - MWPL handling: 80-95% watch linear taper; >= 95% ban (growth=0, P=0, flag BAN)
    - Liquidity damper: Liq = Active_OTM_Notional / prior_55D_median; lambda = min(1, Liq / 0.20)
    - Block2 = 50 + lambda * (Raw - 50)
    """
    hist = sorted(
        [r for r in (prior_55d_records or []) if r.get("fut_shares", 0) > 0 and r.get("spot", 0) > 0],
        key=lambda x: str(x.get("date", "")),
    )[-55:]

    f_t = max(0.0, float(fut_shares_today or 0.0))
    s_t = max(0.0, float(spot_today or 0.0))
    mwpl = max(0.0, float(mwpl_pct or 0.0))
    dte_val = int(dte or 0)

    if f_t <= 0.0 or s_t <= 0.0 or len(hist) < 5:
        return {
            "Fut_OI_Shares": int(round(f_t)),
            "Z_1D": 0.0,
            "Z_5D": 0.0,
            "Z_20D": 0.0,
            "ZR_5D": 0.0,
            "ZR_20D": 0.0,
            "Comp_A_Level": 15.0,
            "Comp_A_Growth": 0.0,
            "Comp_B_Carry": 5.0,
            "Penalty_P": 0.0,
            "Penalty_R": 0.0,
            "Unwinding_Penalty": 0.0,
            "Raw_Commitment": 50.0,
            "Liq_Ratio_55D": 1.0,
            "Lambda_Damper": 1.0,
            "Capital_Commitment_Score": 50.0,
            "Ban_Flag": "BAN" if mwpl >= 95.0 else ("WATCH" if mwpl >= 80.0 else "NORMAL"),
        }

    # Build chronological series of prior log levels and prior log returns
    f_series = [float(r["fut_shares"]) for r in hist]
    s_series = [float(r["spot"]) for r in hist]

    def _hist_log_changes(vals, h):
        out = []
        for idx in range(h, len(vals)):
            if vals[idx - h] > 0 and vals[idx] > 0:
                out.append(math.log(vals[idx] / vals[idx - h]))
        return out

    g1_hist = _hist_log_changes(f_series, 1)
    g5_hist = _hist_log_changes(f_series, 5)
    g20_hist = _hist_log_changes(f_series, 20)

    r5_hist = _hist_log_changes(s_series, 5)
    r20_hist = _hist_log_changes(s_series, 20)
    r1_hist = _hist_log_changes(s_series, 1)

    def _z_for_horizon(cur_val, prev_val, hist_changes):
        if not prev_val or prev_val <= 0 or cur_val <= 0:
            return 0.0
        chg = math.log(cur_val / prev_val)
        sd = _stdev(hist_changes, ddof=1)
        if sd <= 1e-6:
            return 0.0
        return _clamp(chg / sd, -5.0, 5.0)

    f_prev1 = f_series[-1]
    f_prev5 = f_series[-5] if len(f_series) >= 5 else f_series[0]
    f_prev20 = f_series[-20] if len(f_series) >= 20 else f_series[0]

    s_prev5 = s_series[-5] if len(s_series) >= 5 else s_series[0]
    s_prev20 = s_series[-20] if len(s_series) >= 20 else s_series[0]

    z1 = _z_for_horizon(f_t, f_prev1, g1_hist)
    z5 = _z_for_horizon(f_t, f_prev5, g5_hist)
    z20 = _z_for_horizon(f_t, f_prev20, g20_hist)

    sigma_d = _stdev(r1_hist, ddof=1) if len(r1_hist) >= 4 else (_stdev(r20_hist, ddof=1) / math.sqrt(20.0) if r20_hist else 0.015)
    zr5 = (math.log(s_t / s_prev5) / (sigma_d * math.sqrt(5.0))) if (s_prev5 > 0 and sigma_d > 1e-6) else 0.0
    zr20 = (math.log(s_t / s_prev20) / (sigma_d * math.sqrt(20.0))) if (s_prev20 > 0 and sigma_d > 1e-6) else 0.0

    zr5 = _clamp(zr5, -5.0, 5.0)
    zr20 = _clamp(zr20, -5.0, 5.0)

    # Component A (0-90): Level (0-30) + Growth (0-60)
    ln_f_hist = [math.log(v) for v in f_series if v > 0]
    lvl_pctile = _percentile_rank(ln_f_hist, math.log(f_t))
    comp_a_level = 30.0 * lvl_pctile

    growth_raw = 60.0 * (0.6 * _ramp_reward(z20) + 0.4 * _ramp_reward(z5)) * _clamp(zr20 / 1.5, 0.0, 1.0)

    ban_flag = "NORMAL"
    if mwpl >= 95.0:
        ban_flag = "BAN"
        comp_a_growth = 0.0
    elif mwpl >= 80.0:
        ban_flag = "WATCH"
        taper = max(0.0, 1.0 - (mwpl - 80.0) / 15.0)
        comp_a_growth = growth_raw * taper
    else:
        comp_a_growth = growth_raw

    # Component B (0-10): Carry
    if dte_val > 7:
        comp_b_carry = 5.0
    else:
        roll_pct = (_clamp(float(next_fut_shares or 0.0) / f_t, 0.0, 1.0)) if f_t > 0 else 0.0
        same_phase_rolls = [
            float(r.get("roll_pct", 0.0) or 0.0)
            for r in hist
            if int(r.get("dte", 99) or 99) <= 7
        ]
        roll_pctile = _percentile_rank(same_phase_rolls, roll_pct) if same_phase_rolls else roll_pct

        t_years = max(1.0 / 365.0, dte_val / 365.0)
        fair_carry = (risk_free_rate - div_yield) * t_years
        nf_close = float(near_fut_close or 0.0)
        obs_basis = ((nf_close / s_t) - 1.0) if (nf_close > 0 and s_t > 0) else 0.0
        excess_basis = obs_basis - fair_carry

        prior_excess = [
            (((float(r.get("near_close", 0.0) or 0.0) / float(r["spot"])) - 1.0) - ((risk_free_rate - div_yield) * max(1.0 / 365.0, int(r.get("dte", 7) or 7) / 365.0)))
            for r in hist
            if int(r.get("dte", 99) or 99) <= 7 and float(r.get("near_close", 0.0) or 0.0) > 0 and float(r.get("spot", 0.0) or 0.0) > 0
        ]
        eb_sd = _stdev(prior_excess, ddof=1)
        z_eb = _clamp((excess_basis - _mean(prior_excess)) / eb_sd, -3.0, 3.0) if eb_sd > 1e-6 else 0.0
        comp_b_carry = 5.0 * roll_pctile + 5.0 * _clamp(z_eb / 2.0, 0.0, 1.0)

    # Component C (0 to -35): Penalty P (0-25) + R (0-10)
    if ban_flag == "BAN":
        pen_p = 0.0
        pen_r = 0.0
    else:
        pen_p = 25.0 * (0.6 * _ramp_penalty(z20) + 0.4 * _ramp_penalty(z5))
        pen_r = (10.0 * _ramp_penalty(zr5)) if abs(z5) > 0.5 else 0.0

    raw_score = _clamp(comp_a_level + comp_a_growth + comp_b_carry - pen_p - pen_r, 0.0, 100.0)

    # Liquidity damper (lambda = min(1, Liq / 0.20))
    otm_notional = max(0.0, float(active_otm_notional_today or 0.0))
    prior_notionals = [float(x) for x in (prior_55d_otm_notionals or []) if x is not None and float(x) > 0]
    if prior_notionals:
        s_not = sorted(prior_notionals)
        mid = len(s_not) // 2
        med_not = s_not[mid] if len(s_not) % 2 == 1 else 0.5 * (s_not[mid - 1] + s_not[mid])
    else:
        med_not = otm_notional

    liq_ratio = (otm_notional / med_not) if med_not > 0 else 1.0
    lam = min(1.0, liq_ratio / 0.20)
    final_block2 = 50.0 + lam * (raw_score - 50.0)

    return {
        "Fut_OI_Shares": int(round(f_t)),
        "Z_1D": round(z1, 2),
        "Z_5D": round(z5, 2),
        "Z_20D": round(z20, 2),
        "ZR_5D": round(zr5, 2),
        "ZR_20D": round(zr20, 2),
        "Comp_A_Level": round(comp_a_level, 2),
        "Comp_A_Growth": round(comp_a_growth, 2),
        "Comp_B_Carry": round(comp_b_carry, 2),
        "Penalty_P": round(pen_p, 2),
        "Penalty_R": round(pen_r, 2),
        "Unwinding_Penalty": round(pen_p + pen_r, 2),
        "Raw_Commitment": round(raw_score, 2),
        "Liq_Ratio_55D": round(liq_ratio, 2),
        "Lambda_Damper": round(lam, 3),
        "Capital_Commitment_Score": round(final_block2, 1),
        "Ban_Flag": ban_flag,
    }


def combine_block1_and_block2(block1_pcr_score, block2_score, penalty_p, zr_20d=0.0, iv_skew_pct=0.0):
    """
    Orients Block 1 by price & IV skew confirmation before blending 50/50,
    and caps Combined at 60 whenever OI contraction penalty P >= 10.
    """
    b1 = float(block1_pcr_score if block1_pcr_score is not None else 50.0)
    b2 = float(block2_score if block2_score is not None else 50.0)
    p_val = float(penalty_p or 0.0)

    # Orient Block 1 toward bullish sponsorship when price/skew confirm vs bearish hedging
    bearish_hedge = (float(zr_20d or 0.0) < -0.5) and (float(iv_skew_pct or 0.0) < -0.15)
    oriented_b1 = (100.0 - b1) if bearish_hedge else b1

    combined = 0.5 * oriented_b1 + 0.5 * b2
    capped = False
    if p_val >= 10.0 and combined > 60.0:
        combined = 60.0
        capped = True

    return {
        "Oriented_Block1_Score": round(oriented_b1, 1),
        "Combined_Score": round(combined, 1),
        "Unwinding_Cap_Applied": capped,
    }


def upsert_and_export_3y_history(
    new_daily_rows,
    data_dir="data",
    lookback_days=750,
    min_active_days=700,
    rolling_sheet_days=55,
    strike_snapshots=None,
):
    os.makedirs(data_dir, exist_ok=True)
    history_3y_path = os.path.join(data_dir, "fno_history_3y.csv")
    history_roll_path = os.path.join(data_dir, f"fno_history_{rolling_sheet_days}d_pcr.csv")
    latest_path = os.path.join(data_dir, "latest_modified_pcr.csv")

    fieldnames = [
        "Date",
        "Symbol",
        "Spot",
        "DTE",
        "Vol_21D",
        "Active_OTM_Shares",
        "Weighted_Put_Shares",
        "Weighted_Call_Shares",
        "Put_Share_Pt",
        "Logit_Lt",
        "Weighted_PCR",
        "Fut_OI_Shares",
        "Capital_Commitment_Score",
        "Unwinding_Penalty",
        "Penalty_P",
        "Penalty_R",
        "Lambda_Damper",
        "Ban_Flag",
    ]

    existing_map = {}
    if os.path.exists(history_3y_path) and os.path.getsize(history_3y_path) > 0:
        with open(history_3y_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                dt = str(row.get("Date", "") or "").strip()
                sym = str(row.get("Symbol", "") or "").strip().upper()
                if dt and sym:
                    existing_map[(dt, sym)] = {k: row.get(k, "") for k in fieldnames}

    for r in (new_daily_rows or []):
        dt = str(r.get("Date", "") or "").strip()
        sym = str(r.get("Symbol", "") or "").strip().upper()
        if dt and sym:
            existing_map[(dt, sym)] = {k: r.get(k, "") for k in fieldnames}

    all_dates = sorted({dt for dt, _ in existing_map.keys()})
    trimmed_dates = set(all_dates[-lookback_days:]) if lookback_days else set(all_dates)

    kept_rows = [
        row for (dt, _), row in existing_map.items()
        if dt in trimmed_dates
    ]
    kept_rows.sort(key=lambda x: (str(x.get("Date", "")), str(x.get("Symbol", ""))))

    sym_days = {}
    for r in kept_rows:
        sym_days.setdefault(r["Symbol"], set()).add(r["Date"])

    eligible_syms = {
        sym for sym, dset in sym_days.items()
        if len(dset) >= min_active_days
    }
    if not eligible_syms:
        eligible_syms = set(sym_days.keys())

    with open(history_3y_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in kept_rows:
            writer.writerow(r)

    roll_dates = set(sorted(trimmed_dates)[-rolling_sheet_days:])
    roll_rows = [
        r for r in kept_rows
        if r["Date"] in roll_dates and r["Symbol"] in eligible_syms
    ]
    with open(history_roll_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in roll_rows:
            writer.writerow(r)

    latest_dt = max(trimmed_dates) if trimmed_dates else ""
    latest_rows = [
        r for r in kept_rows
        if r["Date"] == latest_dt and r["Symbol"] in eligible_syms
    ]
    with open(latest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in latest_rows:
            writer.writerow(r)

    return {
        "history_3y": history_3y_path,
        "history_rolling": history_roll_path,
        "latest": latest_path,
        "eligible_count": len(eligible_syms),
    }
