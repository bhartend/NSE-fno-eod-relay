import csv
import json
import math
import os


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _mean(vals):
    clean = [float(v) for v in (vals or []) if v is not None and not math.isnan(float(v))]
    return (sum(clean) / len(clean)) if clean else 0.0


def _median(vals):
    clean = sorted(float(v) for v in (vals or []) if v is not None and not math.isnan(float(v)))
    if not clean:
        return 0.0
    mid = len(clean) // 2
    return clean[mid] if len(clean) % 2 == 1 else 0.5 * (clean[mid - 1] + clean[mid])


def _percentile_val(vals, q):
    clean = sorted(float(v) for v in (vals or []) if v is not None and not math.isnan(float(v)))
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    pos = _clamp(float(q), 0.0, 1.0) * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return clean[lo]
    frac = pos - lo
    return clean[lo] * (1.0 - frac) + clean[hi] * frac


def _winsorize(vals, lo_q=0.05, hi_q=0.95):
    clean = [float(v) for v in (vals or []) if v is not None and not math.isnan(float(v))]
    if len(clean) < 4:
        return clean
    lo_v = _percentile_val(clean, lo_q)
    hi_v = _percentile_val(clean, hi_q)
    return [_clamp(v, lo_v, hi_v) for v in clean]


def _stdev(vals, ddof=1):
    clean = [float(v) for v in (vals or []) if v is not None and not math.isnan(float(v))]
    n = len(clean)
    if n <= ddof:
        return 0.0
    m = _mean(clean)
    var = sum((x - m) ** 2 for x in clean) / (n - ddof)
    return math.sqrt(max(0.0, var))


def _percentile_rank(series_vals, current_val):
    clean = [float(v) for v in (series_vals or []) if v is not None and not math.isnan(float(v))]
    if not clean:
        return 0.5
    if len(clean) == 1:
        return 1.0 if current_val >= clean[0] else 0.0
    leq = sum(1 for v in clean if v <= current_val)
    return _clamp(leq / len(clean), 0.0, 1.0)


def _z_score(val, hist_vals, min_obs=5, clip_lim=5.0):
    clean = [float(v) for v in (hist_vals or []) if v is not None and not math.isnan(float(v))]
    if len(clean) < min_obs:
        return 0.0
    sd = _stdev(clean, ddof=1)
    if sd <= 1e-8:
        return 0.0
    return _clamp((float(val) - _mean(clean)) / sd, -clip_lim, clip_lim)


def _ramp_reward(z):
    """s(z) = clip(z / 2, 0, 1)"""
    return _clamp(z / 2.0, 0.0, 1.0)


def _ramp_penalty(z):
    """u(z) = clip(-z / 2, 0, 1)"""
    return _clamp(-z / 2.0, 0.0, 1.0)


def _ramp_centered(x):
    """c(x) = clip(x / 2, -1, 1)"""
    return _clamp(float(x) / 2.0, -1.0, 1.0)


def _extract_spot_num(item):
    if item is None:
        return 0.0
    if isinstance(item, (tuple, list)):
        if len(item) >= 2:
            item = item[1]
        elif len(item) == 1:
            item = item[0]
        else:
            return 0.0
    try:
        return float(item)
    except (TypeError, ValueError):
        return 0.0


def compute_shared_volatilities(prior_spots_by_sym, today_spots_by_sym):
    """
    Shared daily log vol across all blocks:
      sigma_d = 0.7 * own_20D_daily_log_vol + 0.3 * cross_sectional_median
      sigma_H = sigma_d * sqrt(21)
    Returns {sym: {"sigma_d": ..., "sigma_h": ..., "zr_20": ...}}.
    """
    own_vols = {}
    zr20_by_sym = {}

    all_syms = sorted(set(prior_spots_by_sym.keys()) | set(today_spots_by_sym.keys()))
    for sym in all_syms:
        raw_hist = prior_spots_by_sym.get(sym) or []
        hist = [sp for sp in (_extract_spot_num(x) for x in raw_hist) if sp > 0][-20:]
        today_sp = _extract_spot_num(today_spots_by_sym.get(sym))
        closes = hist + ([today_sp] if today_sp > 0 else [])

        if len(closes) >= 6:
            rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0]
            vol_d = _stdev(rets, ddof=1) if len(rets) >= 5 else 0.015
        else:
            vol_d = 0.015

        own_vols[sym] = vol_d if vol_d > 1e-6 else 0.015

        if len(hist) >= 20 and today_sp > 0 and hist[-20] > 0 and own_vols[sym] > 1e-6:
            r20 = math.log(today_sp / hist[-20])
            zr20_by_sym[sym] = _clamp(r20 / (own_vols[sym] * math.sqrt(20.0)), -5.0, 5.0)
        else:
            zr20_by_sym[sym] = 0.0

    cs_med = _median(list(own_vols.values())) or 0.015
    out = {}
    for sym in all_syms:
        sd = 0.7 * own_vols[sym] + 0.3 * cs_med
        sd = max(1e-5, sd)
        out[sym] = {
            "sigma_d": sd,
            "sigma_h": sd * math.sqrt(21.0),
            "zr_20": zr20_by_sym.get(sym, 0.0),
        }
    return out


def compute_clamped_vol_21d(prior_spots, current_spot, shared_sigma_h=None):
    """Uses shared sigma_H when supplied; falls back to 21D realized vol."""
    if shared_sigma_h is not None and float(shared_sigma_h) > 0:
        return float(shared_sigma_h)
    closes = [sp for sp in (_extract_spot_num(x) for x in (prior_spots or [])) if sp > 0][-20:]
    cur_sp = _extract_spot_num(current_spot)
    if cur_sp > 0:
        closes.append(cur_sp)
    if len(closes) < 5:
        return 0.06
    log_rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes)) if closes[i - 1] > 0]
    if len(log_rets) < 4:
        return 0.06
    return max(1e-4, _stdev(log_rets, ddof=1) * math.sqrt(21.0))


def compute_gaussian_otm_pcr(
    strike_rows,
    spot_close,
    dte,
    trade_date,
    symbol,
    prior_spots=None,
    default_lot_size=1.0,
    shared_sigma_h=None,
):
    """Block 1: Volatility-scaled Gaussian distance-weighted OTM option metrics."""
    spot = float(spot_close or 0.0)
    vol_21d = compute_clamped_vol_21d(prior_spots, spot, shared_sigma_h=shared_sigma_h)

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

        c_sh = max(0.0, float(r["call_shares"])) if ("call_shares" in r and r["call_shares"] is not None) else max(0.0, c_oi * lot)
        p_sh = max(0.0, float(r["put_shares"])) if ("put_shares" in r and r["put_shares"] is not None) else max(0.0, p_oi * lot)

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
    shared_sigma_d=None,
    risk_free_rate=0.065,
    div_yield=0.012,
):
    """Block 2: Capital Commitment (0-100 scale centered at 50) + Z_Excess_Basis."""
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
            "Z_Excess_Basis": 0.0,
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
    r1_hist = _hist_log_changes(s_series, 1)
    r20_hist = _hist_log_changes(s_series, 20)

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

    if shared_sigma_d is not None and float(shared_sigma_d) > 1e-6:
        sigma_d = float(shared_sigma_d)
    else:
        sigma_d = _stdev(r1_hist, ddof=1) if len(r1_hist) >= 4 else (_stdev(r20_hist, ddof=1) / math.sqrt(20.0) if r20_hist else 0.015)

    zr5 = _clamp((math.log(s_t / s_prev5) / (sigma_d * math.sqrt(5.0))) if (s_prev5 > 0 and sigma_d > 1e-6) else 0.0, -5.0, 5.0)
    zr20 = _clamp((math.log(s_t / s_prev20) / (sigma_d * math.sqrt(20.0))) if (s_prev20 > 0 and sigma_d > 1e-6) else 0.0, -5.0, 5.0)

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

    t_years = max(1.0 / 365.0, max(1, dte_val) / 365.0)
    fair_carry = (risk_free_rate - div_yield) * t_years
    nf_close = float(near_fut_close or 0.0)
    obs_basis = ((nf_close / s_t) - 1.0) if (nf_close > 0 and s_t > 0) else 0.0
    excess_basis = obs_basis - fair_carry

    prior_excess = [
        (((float(r.get("near_close", 0.0) or 0.0) / float(r["spot"])) - 1.0) - ((risk_free_rate - div_yield) * max(1.0 / 365.0, max(1, int(r.get("dte", 7) or 7)) / 365.0)))
        for r in hist
        if float(r.get("near_close", 0.0) or 0.0) > 0 and float(r.get("spot", 0.0) or 0.0) > 0
    ]
    eb_sd = _stdev(prior_excess, ddof=1)
    z_eb = _clamp((excess_basis - _mean(prior_excess)) / eb_sd, -4.0, 4.0) if eb_sd > 1e-6 else 0.0

    if dte_val > 7:
        comp_b_carry = 5.0
    else:
        roll_pct = _clamp(float(next_fut_shares or 0.0) / f_t, 0.0, 1.0) if f_t > 0 else 0.0
        same_phase_rolls = [
            float(r.get("roll_pct", 0.0) or 0.0)
            for r in hist
            if int(r.get("dte", 99) or 99) <= 7
        ]
        roll_pctile = _percentile_rank(same_phase_rolls, roll_pct) if same_phase_rolls else roll_pct
        comp_b_carry = 5.0 * roll_pctile + 5.0 * _clamp(z_eb / 2.0, 0.0, 1.0)

    if ban_flag == "BAN":
        pen_p = 0.0
        pen_r = 0.0
    else:
        pen_p = 25.0 * (0.6 * _ramp_penalty(z20) + 0.4 * _ramp_penalty(z5))
        pen_r = (10.0 * _ramp_penalty(zr5)) if abs(z5) > 0.5 else 0.0

    raw_score = _clamp(comp_a_level + comp_a_growth + comp_b_carry - pen_p - pen_r, 0.0, 100.0)

    otm_notional = max(0.0, float(active_otm_notional_today or 0.0))
    prior_notionals = [float(x) for x in (prior_55d_otm_notionals or []) if x is not None and float(x) > 0]
    med_not = _median(prior_notionals) if prior_notionals else otm_notional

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
        "Z_Excess_Basis": round(z_eb, 3),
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


def _put_proximity_band(d_put):
    if d_put < 0.3:
        return 0.0
    if d_put < 0.5:
        return (d_put - 0.3) / 0.2
    if d_put <= 1.5:
        return 1.0
    if d_put < 2.5:
        return (2.5 - d_put) / 1.0
    return 0.0


def _bucket_otm_notional(opt_rows, spot, sigma_h, side, bin_width=0.25, max_z=3.0):
    if spot <= 0 or sigma_h <= 1e-6 or not opt_rows:
        return []
    bins = {}
    for r in opt_rows:
        k = float(r.get("strike", 0.0) or 0.0)
        if k <= 0:
            continue
        opt_tp = str(r.get("opt_tp", "") or "").upper()
        if side == "PUT" and (opt_tp != "PE" or k > spot):
            continue
        if side == "CALL" and (opt_tp != "CE" or k < spot):
            continue
        oi = float(r.get("oi", 0.0) or 0.0)
        lot = float(r.get("lot_size", 1.0) or 1.0)
        if lot <= 0:
            lot = 1.0
        notional = max(0.0, oi * lot * spot)
        if notional <= 0:
            continue
        z_k = math.log(k / spot) / sigma_h
        if abs(z_k) > max_z:
            continue
        b_idx = int(math.floor(z_k / bin_width))
        entry = bins.setdefault(b_idx, {"b_idx": b_idx, "notional": 0.0, "k_notional": 0.0})
        entry["notional"] += notional
        entry["k_notional"] += k * notional

    out = []
    for b_idx in sorted(bins.keys()):
        b = bins[b_idx]
        centroid_k = (b["k_notional"] / b["notional"]) if b["notional"] > 0 else spot
        out.append({
            "b_idx": b_idx,
            "notional": b["notional"],
            "centroid_k": centroid_k,
        })
    return out


def _estimate_atm_skew_and_ivr(near_opts, next_opts, spot, sigma_h, dte, prior_55d_skew_ivr=None):
    pool = next_opts if (int(dte or 0) <= 7 and next_opts) else near_opts
    if spot <= 0 or sigma_h <= 1e-6 or not pool:
        return {"skew_diff": None, "atm_iv": None, "ivr_55": 0.5, "thin_iv": True}

    band_lo = spot * math.exp(-0.5 * sigma_h)
    band_hi = spot * math.exp(0.5 * sigma_h)
    t_yr = max(1.0 / 365.0, max(1, int(dte or 15)) / 365.0)
    sqrt_t = math.sqrt(t_yr)

    call_ivs = []
    put_ivs = []
    for r in pool:
        k = float(r.get("strike", 0.0) or 0.0)
        px = float(r.get("close", 0.0) or 0.0)
        oi = float(r.get("oi", 0.0) or 0.0)
        if k < band_lo or k > band_hi or px <= 0 or oi <= 0:
            continue
        iv_approx = _clamp((px / spot) * math.sqrt(2.0 * math.pi) / sqrt_t, 0.02, 2.5)
        opt_tp = str(r.get("opt_tp", "") or "").upper()
        if opt_tp == "CE":
            call_ivs.append(iv_approx)
        elif opt_tp == "PE":
            put_ivs.append(iv_approx)

    if not call_ivs or not put_ivs:
        return {"skew_diff": None, "atm_iv": None, "ivr_55": 0.5, "thin_iv": True}

    c_iv = _median(call_ivs)
    p_iv = _median(put_ivs)
    atm_iv = 0.5 * (c_iv + p_iv)
    skew_diff = c_iv - p_iv

    hist_list = prior_55d_skew_ivr or []
    prior_skews = [float(x["skew_diff"]) for x in hist_list if x.get("skew_diff") is not None]
    prior_ivs = [float(x["atm_iv"]) for x in hist_list if x.get("atm_iv") is not None]

    ivr_55 = _percentile_rank(prior_ivs, atm_iv) if prior_ivs else 0.5
    return {
        "skew_diff": skew_diff,
        "atm_iv": atm_iv,
        "ivr_55": ivr_55,
        "thin_iv": False,
        "prior_skews": prior_skews,
    }


def compute_option_walls_skew_block3(
    near_opts,
    next_opts,
    spot_today,
    dte,
    shared_sigma_h,
    zr_20=0.0,
    prior_55d_records=None,
    prev_day_put_wall=None,
    prev_day_call_wall=None,
    prev_5d_near_opts=None,
    prev_5d_next_opts=None,
    liq_ratio_55d=1.0,
    active_otm_notional_today=0.0,
    prior_55d_otm_notionals=None,
):
    """Block 3: Option Walls, Headroom & Volatility Skew (0-100 scale centered at 50)."""
    s_t = max(0.0, float(spot_today or 0.0))
    sig_h = max(1e-4, float(shared_sigma_h or 0.06))
    dte_val = int(dte or 0)
    hist = sorted(
        [r for r in (prior_55d_records or []) if str(r.get("date", ""))],
        key=lambda x: str(x.get("date", "")),
    )[-55:]

    if s_t <= 0.0:
        return {
            "Put_Wall_K": 0.0,
            "Call_Wall_K": 0.0,
            "D_Put_Sigma": 0.0,
            "D_Call_Sigma": 0.0,
            "Comp_A_PutFloor": 0.0,
            "Comp_B_CallRoom": 0.0,
            "Comp_C_Skew": 0.0,
            "Thin_IV_Flag": True,
            "Raw_Block3": 50.0,
            "Block3_Score": 50.0,
        }

    use_next_for_walls = (dte_val <= 3 and bool(next_opts))
    wall_pool = next_opts if use_next_for_walls else (near_opts + next_opts)
    f_mult = 0.5 if (dte_val <= 3 and not use_next_for_walls) else 1.0

    put_bins = _bucket_otm_notional(wall_pool, s_t, sig_h, "PUT", bin_width=0.25, max_z=3.0)
    call_bins = _bucket_otm_notional(wall_pool, s_t, sig_h, "CALL", bin_width=0.25, max_z=3.0)

    def _select_wall_with_hysteresis(bins, prev_k):
        if not bins:
            return (s_t * 0.95, 0.0, 1.0)
        best = max(bins, key=lambda b: b["notional"])
        tot_not = sum(b["notional"] for b in bins) or 1.0
        chosen = best
        if prev_k is not None and float(prev_k) > 0:
            prev_z = math.log(float(prev_k) / s_t) / sig_h
            prev_b_idx = int(math.floor(prev_z / 0.25))
            prev_bin = next((b for b in bins if b["b_idx"] == prev_b_idx), None)
            if prev_bin and best["b_idx"] != prev_b_idx:
                if best["notional"] < 1.20 * prev_bin["notional"]:
                    chosen = prev_bin
        share = _clamp(chosen["notional"] / tot_not, 0.0, 1.0)
        return (chosen["centroid_k"], chosen["notional"], share)

    put_wall_k, put_wall_not, put_share = _select_wall_with_hysteresis(put_bins, prev_day_put_wall)
    call_wall_k, call_wall_not, call_share = _select_wall_with_hysteresis(call_bins, prev_day_call_wall)

    d_put = math.log(s_t / put_wall_k) / sig_h if put_wall_k > 0 else 0.0
    d_call = math.log(call_wall_k / s_t) / sig_h if call_wall_k > 0 else 0.0

    prior_put_shares = [float(r["put_wall_share"]) for r in hist if r.get("put_wall_share") is not None]
    prior_call_shares = [float(r["call_wall_share"]) for r in hist if r.get("call_wall_share") is not None]
    wz_put = _z_score(put_share, prior_put_shares)
    wz_call = _z_score(call_share, prior_call_shares)

    prev5_pool = (prev_5d_next_opts if use_next_for_walls else ((prev_5d_near_opts or []) + (prev_5d_next_opts or [])))

    def _zone_notional(pool, center_k, half_width_sigma=0.25):
        if not pool or center_k <= 0:
            return 0.0
        lo_k = center_k * math.exp(-half_width_sigma * sig_h)
        hi_k = center_k * math.exp(half_width_sigma * sig_h)
        total = 0.0
        for r in pool:
            k = float(r.get("strike", 0.0) or 0.0)
            if lo_k <= k <= hi_k:
                oi = float(r.get("oi", 0.0) or 0.0)
                lot = float(r.get("lot_size", 1.0) or 1.0)
                total += max(0.0, oi * (lot if lot > 0 else 1.0) * s_t)
        return total

    prev5_put_not = _zone_notional(prev5_pool, put_wall_k, 0.25)
    prev5_call_not = _zone_notional(prev5_pool, call_wall_k, 0.25)

    g5_put = math.log(max(1.0, put_wall_not) / max(1.0, prev5_put_not)) if (put_wall_not > 0 and prev5_put_not > 0) else 0.0
    g5_call = math.log(max(1.0, call_wall_not) / max(1.0, prev5_call_not)) if (call_wall_not > 0 and prev5_call_not > 0) else 0.0

    prior_g5_put = [float(r["g5_put_wall"]) for r in hist if r.get("g5_put_wall") is not None]
    prior_g5_call = [float(r["g5_call_wall"]) for r in hist if r.get("g5_call_wall") is not None]
    gz_put = _z_score(g5_put, prior_g5_put)
    gz_call = _z_score(g5_call, prior_g5_call)

    breached = (prev_day_put_wall is not None and float(prev_day_put_wall) > 0 and s_t < float(prev_day_put_wall))
    if breached:
        comp_a = -10.0
    else:
        f_prox = _put_proximity_band(d_put) * f_mult
        comp_a = _clamp(20.0 * f_prox * (0.5 * _ramp_centered(wz_put) + 0.5 * _ramp_centered(gz_put)), -20.0, 20.0)

    momentum_m = _clamp(float(zr_20 or 0.0), 0.0, 1.0)
    headroom_pts = 15.0 * momentum_m * (2.0 * _clamp(d_call / 1.5, 0.0, 1.0) - 1.0)
    near_wall_pen = 0.0
    if d_call < 0.75:
        near_wall_pen = 10.0 * (1.0 - _clamp(d_call / 0.75, 0.0, 1.0)) * _clamp(gz_call / 2.0, 0.0, 1.0)
    comp_b = _clamp(headroom_pts - near_wall_pen, -20.0, 20.0)

    skew_info = _estimate_atm_skew_and_ivr(near_opts, next_opts, s_t, sig_h, dte_val, prior_55d_skew_ivr=hist)
    thin_iv = bool(skew_info.get("thin_iv", True))
    if thin_iv or skew_info.get("skew_diff") is None:
        comp_c = 0.0
    else:
        z_skew = _z_score(skew_info["skew_diff"], skew_info.get("prior_skews", []))
        ivr_55 = float(skew_info.get("ivr_55", 0.5))
        rich_iv_fade = 1.0 - _clamp((ivr_55 * 100.0 - 50.0) / 30.0, 0.0, 1.0)
        comp_c = _clamp(10.0 * _ramp_centered(z_skew) * rich_iv_fade, -10.0, 10.0)

    raw_block3 = _clamp(50.0 + comp_a + comp_b + comp_c, 0.0, 100.0)

    otm_not = max(0.0, float(active_otm_notional_today or 0.0))
    prior_not = [float(x) for x in (prior_55d_otm_notionals or []) if x is not None and float(x) > 0]
    med_not = _median(prior_not) if prior_not else (otm_not if otm_not > 0 else 1.0)
    liq_ratio = float(liq_ratio_55d) if (liq_ratio_55d and not prior_not) else ((otm_not / med_not) if med_not > 0 else 1.0)
    lam = min(1.0, liq_ratio / 0.20)
    final_block3 = 50.0 + lam * (raw_block3 - 50.0)

    return {
        "Put_Wall_K": round(put_wall_k, 2),
        "Call_Wall_K": round(call_wall_k, 2),
        "Put_Wall_Share": round(put_share, 4),
        "Call_Wall_Share": round(call_share, 4),
        "D_Put_Sigma": round(d_put, 3),
        "D_Call_Sigma": round(d_call, 3),
        "G5_Put_Wall": round(g5_put, 4),
        "G5_Call_Wall": round(g5_call, 4),
        "ATM_IV_Est": round(skew_info["atm_iv"], 4) if skew_info.get("atm_iv") is not None else None,
        "Skew_Diff_Est": round(skew_info["skew_diff"], 4) if skew_info.get("skew_diff") is not None else None,
        "Comp_A_PutFloor": round(comp_a, 2),
        "Comp_B_CallRoom": round(comp_b, 2),
        "Comp_C_Skew": round(comp_c, 2),
        "Thin_IV_Flag": thin_iv,
        "Raw_Block3": round(raw_block3, 2),
        "Block3_Score": round(final_block3, 1),
    }


def compute_cash_delivery_block4(
    deliv_history_rows,
    spot_today,
    spot_5d_ago,
    shared_sigma_d,
    z_excess_basis=0.0,
    fut_z_5d=0.0,
    allow_low_deliv_down_bonus=True,
    exclude_events_from_baseline=True,
):
    """
    Revised Block 4: Cash Delivery & Spot Direction Confirmation (0-100 scale centered at 50).
      - Expects deliv_history_rows sorted chronologically up to today (latest 5 rows = 5D VW window).
      - Baseline window: sessions t-60 to t-6 (up to 55 sessions), excluding expiry (dte <= 1),
        event/rebalance days (when exclude_events_from_baseline=True), and winsorizing [5%, 95%].
      - Signal: Z = clip((Deliv_5D_VW - mu) / (sigma / sqrt(5)), -3, 3)
      - Direction: Dir = clip(zr_5, -1, 1), where zr_5 = ln(S_t / S_{t-5}) / (sigma_d * sqrt(5))
      - Component A: 40 * Dir * clip(Z / 2, -1, 1)
        If allow_low_deliv_down_bonus is False, zero out positive A when zr_5 < 0.
      - Arbitrage check: if Z_Excess_Basis > 1.5 and fut_z_5d > 0, halve positive A and set ARB_RISK.
      - Damper: lambda4 = min(1, n_valid / 40) * min(1, TurnoverRatio_5D / 0.20).
        If n_valid < 40, output Block4 = 50.0 with NO_DELIV flag.
    """
    rows = sorted(
        [r for r in (deliv_history_rows or []) if str(r.get("date", ""))],
        key=lambda x: str(x.get("date", "")),
    )

    if len(rows) < 5:
        return {
            "Deliv_5D_VW": 0.0,
            "Deliv_Z": 0.0,
            "Dir_5D": 0.0,
            "Comp_A_Deliv": 0.0,
            "Lambda4_Damper": 0.0,
            "Block4_Score": 50.0,
            "No_Deliv_Flag": True,
            "Arb_Risk_Flag": False,
            "Valid_Sessions": 0,
        }

    last5 = rows[-5:]
    sum_deliv_qty = sum(max(0.0, float(r.get("deliv_qty", 0.0) or 0.0)) for r in last5)
    sum_trd_qty = sum(max(0.0, float(r.get("trd_qty", 0.0) or 0.0)) for r in last5)
    if sum_trd_qty > 0 and sum_deliv_qty > 0:
        deliv_5d_vw = _clamp((sum_deliv_qty / sum_trd_qty) * 100.0, 0.0, 100.0)
    else:
        deliv_5d_vw = _mean([float(r.get("deliv_per", 0.0) or 0.0) for r in last5])

    # Baseline candidates: sessions strictly prior to the last 5 days, up to 55 sessions (t-60 .. t-6)
    prior_pool = rows[:-5][-55:]
    clean_deliv_vals = []
    baseline_turnovers = []

    for r in prior_pool:
        is_exp = bool(r.get("is_expiry", False))
        is_rebal = bool(r.get("is_rebalance", False))
        is_evt = bool(r.get("is_event", False)) if exclude_events_from_baseline else False
        if is_exp or is_rebal or is_evt:
            continue
        dp = float(r.get("deliv_per", 0.0) or 0.0)
        if dp > 0.0:
            clean_deliv_vals.append(dp)
        tv = float(r.get("turnover", 0.0) or 0.0)
        if tv > 0.0:
            baseline_turnovers.append(tv)

    n_valid = len(clean_deliv_vals)
    last5_turnovers = [float(r.get("turnover", 0.0) or 0.0) for r in last5 if float(r.get("turnover", 0.0) or 0.0) > 0]
    med_turnover = _median(baseline_turnovers)
    mean5_turnover = _mean(last5_turnovers)
    turnover_ratio = (mean5_turnover / med_turnover) if (med_turnover > 0 and mean5_turnover > 0) else 1.0

    if n_valid < 40:
        return {
            "Deliv_5D_VW": round(deliv_5d_vw, 2),
            "Deliv_Z": 0.0,
            "Dir_5D": 0.0,
            "Comp_A_Deliv": 0.0,
            "Lambda4_Damper": 0.0,
            "Block4_Score": 50.0,
            "No_Deliv_Flag": True,
            "Arb_Risk_Flag": False,
            "Valid_Sessions": n_valid,
        }

    wins_deliv = _winsorize(clean_deliv_vals, 0.05, 0.95)
    mu_d = _mean(wins_deliv)
    sd_d = _stdev(wins_deliv, ddof=1)
    denom_5d = (sd_d / math.sqrt(5.0)) if sd_d > 1e-6 else 1.0
    z_deliv = _clamp((deliv_5d_vw - mu_d) / denom_5d, -3.0, 3.0)

    s_t = float(spot_today or 0.0)
    s_5 = float(spot_5d_ago or 0.0)
    sig_d = max(1e-5, float(shared_sigma_d or 0.015))
    if s_t > 0.0 and s_5 > 0.0:
        zr_5 = _clamp(math.log(s_t / s_5) / (sig_d * math.sqrt(5.0)), -5.0, 5.0)
    else:
        zr_5 = 0.0

    dir_5d = _clamp(zr_5, -1.0, 1.0)
    comp_a = 40.0 * dir_5d * _clamp(z_deliv / 2.0, -1.0, 1.0)

    # Testable interaction: low delivery on falling price can score mildly positive via Dir * Z when Z < 0 and Dir < 0.
    # If disabled, zero out positive A when price direction is negative.
    if not allow_low_deliv_down_bonus and dir_5d < 0.0 and comp_a > 0.0:
        comp_a = 0.0

    arb_risk = (float(z_excess_basis or 0.0) > 1.5) and (float(fut_z_5d or 0.0) > 0.0)
    if arb_risk and comp_a > 0.0:
        comp_a *= 0.5

    comp_a = _clamp(comp_a, -40.0, 40.0)
    raw_block4 = _clamp(50.0 + comp_a, 10.0, 90.0)

    lam4 = min(1.0, n_valid / 40.0) * min(1.0, turnover_ratio / 0.20)
    final_block4 = 50.0 + lam4 * (raw_block4 - 50.0)

    return {
        "Deliv_5D_VW": round(deliv_5d_vw, 2),
        "Deliv_Z": round(z_deliv, 2),
        "Dir_5D": round(dir_5d, 2),
        "Comp_A_Deliv": round(comp_a, 2),
        "Lambda4_Damper": round(lam4, 3),
        "Block4_Score": round(final_block4, 1),
        "No_Deliv_Flag": False,
        "Arb_Risk_Flag": arb_risk,
        "Valid_Sessions": n_valid,
    }


def _cross_sectional_percentiles(vals_by_sym):
    valid = [(k, float(v)) for k, v in vals_by_sym.items() if v is not None and not math.isnan(float(v))]
    n = len(valid)
    if n == 0:
        return {}
    if n == 1:
        return {valid[0][0]: 50.0}
    sorted_vals = sorted(v for _, v in valid)
    out = {}
    for sym, val in valid:
        below = sum(1 for x in sorted_vals if x < val)
        eq = sum(1 for x in sorted_vals if x == val)
        pct = ((below + 0.5 * eq) / n) * 100.0
        out[sym] = round(_clamp(pct, 0.0, 100.0), 1)
    return out


def compute_daily_composite_scores(
    stock_metrics_list,
    wall_test_passed=False,
    days_to_event_by_sym=None,
    shrink_toward_equal_ic=0.5,
    ic_weights_hint=None,
):
    """
    Combines Blocks 1-4 via daily cross-sectional percentile ranks:
      - Base weights: 0.30 / 0.30 / 0.20 / 0.20 (Block 3 capped at 0.20 until wall test passes)
      - Blend partial step toward rank-IC weights if provided
      - Cap at 60 if Block 2 Penalty P >= 10
      - If event within <= 5 trading days: Composite = 50 + 0.5 * (Composite - 50) and flag EVENT
    """
    ev_map = days_to_event_by_sym or {}

    b1_raw, b2_raw, b3_raw, b4_raw = {}, {}, {}, {}
    for item in (stock_metrics_list or []):
        sym = str(item.get("Symbol", "")).strip().upper()
        if not sym:
            continue
        b1 = float(item.get("PCR_Score", 50.0) or 50.0)
        zr20 = float(item.get("ZR_20D", 0.0) or 0.0)
        skew_d = float(item.get("Skew_Diff_Est", 0.0) or 0.0)
        oriented_b1 = (100.0 - b1) if (zr20 < -0.5 and skew_d < -0.02) else b1

        b1_raw[sym] = oriented_b1
        b2_raw[sym] = float(item.get("Capital_Commitment_Score", 50.0) or 50.0)
        b3_raw[sym] = float(item.get("Block3_Score", 50.0) or 50.0)
        b4_raw[sym] = float(item.get("Block4_Score", 50.0) or 50.0)

    p1 = _cross_sectional_percentiles(b1_raw)
    p2 = _cross_sectional_percentiles(b2_raw)
    p3 = _cross_sectional_percentiles(b3_raw)
    p4 = _cross_sectional_percentiles(b4_raw)

    w1, w2, w3, w4 = 0.30, 0.30, 0.20, 0.20
    if not wall_test_passed and w3 > 0.20:
        excess = w3 - 0.20
        w3 = 0.20
        denom = max(1e-9, w1 + w2 + w4)
        w1 += excess * (w1 / denom)
        w2 += excess * (w2 / denom)
        w4 += excess * (w4 / denom)

    if ic_weights_hint and len(ic_weights_hint) == 4:
        hs = [max(0.0, float(x)) for x in ic_weights_hint]
        s_h = sum(hs)
        if s_h > 0:
            h1, h2, h3, h4 = [x / s_h for x in hs]
            alpha = _clamp(float(shrink_toward_equal_ic or 0.0), 0.0, 1.0)
            w1 = (1.0 - alpha) * w1 + alpha * h1
            w2 = (1.0 - alpha) * w2 + alpha * h2
            w3 = (1.0 - alpha) * w3 + alpha * h3
            w4 = (1.0 - alpha) * w4 + alpha * h4
            if not wall_test_passed and w3 > 0.20:
                excess = w3 - 0.20
                w3 = 0.20
                denom = max(1e-9, w1 + w2 + w4)
                w1 += excess * (w1 / denom)
                w2 += excess * (w2 / denom)
                w4 += excess * (w4 / denom)
            tot_w = w1 + w2 + w3 + w4
            w1, w2, w3, w4 = w1 / tot_w, w2 / tot_w, w3 / tot_w, w4 / tot_w

    results = {}
    for item in (stock_metrics_list or []):
        sym = str(item.get("Symbol", "")).strip().upper()
        if not sym:
            continue
        r1 = p1.get(sym, 50.0)
        r2 = p2.get(sym, 50.0)
        r3 = p3.get(sym, 50.0)
        r4 = p4.get(sym, 50.0)

        comp = w1 * r1 + w2 * r2 + w3 * r3 + w4 * r4
        pen_p = float(item.get("Penalty_P", 0.0) or 0.0)
        ban_flag = str(item.get("Ban_Flag", "NORMAL") or "NORMAL").upper()
        capped = False

        if ban_flag != "BAN" and pen_p >= 10.0 and comp > 60.0:
            comp = 60.0
            capped = True

        ev_days = ev_map.get(sym)
        event_flag = (ev_days is not None and int(ev_days) <= 5)
        if event_flag:
            comp = 50.0 + 0.5 * (comp - 50.0)

        flags = []
        if ban_flag == "BAN":
            flags.append("BAN")
        elif ban_flag == "WATCH":
            flags.append("WATCH")
        if event_flag:
            flags.append("EVENT")
        if item.get("Thin_IV_Flag"):
            flags.append("THIN_IV")
        if item.get("No_Deliv_Flag"):
            flags.append("NO_DELIV")
        if item.get("Arb_Risk_Flag"):
            flags.append("ARB_RISK")

        results[sym] = {
            "Pctl_Block1": r1,
            "Pctl_Block2": r2,
            "Pctl_Block3": r3,
            "Pctl_Block4": r4,
            "Composite_Score": round(_clamp(comp, 0.0, 100.0), 1),
            "Unwinding_Cap_60": capped,
            "Event_Flag": event_flag,
            "Flags": ",".join(flags),
        }

    return results


def run_put_wall_breach_test(records_by_sym, horizons=(5, 20)):
    buckets = {
        "d_put < 0.3": [],
        "0.3 <= d_put < 0.5": [],
        "0.5 <= d_put <= 1.5": [],
        "1.5 < d_put <= 2.5": [],
        "d_put > 2.5": [],
    }
    all_breach = {h: [] for h in horizons}

    for _, rows in (records_by_sym or {}).items():
        s_rows = sorted(rows, key=lambda x: str(x.get("Date", "")))
        for i, r in enumerate(s_rows):
            pw = float(r.get("Put_Wall_K", 0.0) or 0.0)
            dp = float(r.get("D_Put_Sigma", 0.0) or 0.0)
            if pw <= 0:
                continue
            if dp < 0.3:
                b_key = "d_put < 0.3"
            elif dp < 0.5:
                b_key = "0.3 <= d_put < 0.5"
            elif dp <= 1.5:
                b_key = "0.5 <= d_put <= 1.5"
            elif dp <= 2.5:
                b_key = "1.5 < d_put <= 2.5"
            else:
                b_key = "d_put > 2.5"

            obs = {}
            valid_any = False
            for h in horizons:
                if i + h < len(s_rows):
                    fut_close = float(s_rows[i + h].get("Spot", 0.0) or 0.0)
                    if fut_close > 0:
                        breached = 1.0 if fut_close < pw else 0.0
                        obs[h] = breached
                        all_breach[h].append(breached)
                        valid_any = True
            if valid_any:
                buckets[b_key].append(obs)

    summary = {
        "unconditional_breach_rate": {
            f"{h}d": round(_mean(all_breach[h]), 4) for h in horizons
        },
        "buckets": {},
    }
    for b_key, items in buckets.items():
        b_stats = {"count": len(items)}
        for h in horizons:
            vals = [x[h] for x in items if h in x]
            b_stats[f"breach_{h}d"] = round(_mean(vals), 4) if vals else None
        summary["buckets"][b_key] = b_stats

    return summary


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
        "Put_Wall_K",
        "Call_Wall_K",
        "D_Put_Sigma",
        "D_Call_Sigma",
        "Comp_A_PutFloor",
        "Comp_B_CallRoom",
        "Comp_C_Skew",
        "Block3_Score",
        "Deliv_5D_VW",
        "Deliv_Z",
        "Dir_5D",
        "Lambda4_Damper",
        "Block4_Score",
        "Composite_Score",
        "Flags",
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
