import csv
import io
import os
import statistics
import time
import zipfile
from datetime import datetime, timedelta, timezone
import requests

IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}

# Map legacy / renamed symbols to their current active NSE symbol
SYMBOL_ALIASES: dict[str, str] = {
    "ICICIPRULI": "ICICILIFE",
    "LTIM": "LTM",
}

os.makedirs("data", exist_ok=True)
session = requests.Session()
session.headers.update(HEADERS)


def canonical_symbol(sym: str) -> str:
    s = str(sym or "").strip().upper()
    return SYMBOL_ALIASES.get(s, s)


def _lookup_snap(snap_dict, sym):
    if not snap_dict:
        return None
    if sym in snap_dict:
        return snap_dict[sym]
    canon = canonical_symbol(sym)
    if canon in snap_dict:
        return snap_dict[canon]
    for old_s, new_s in SYMBOL_ALIASES.items():
        if new_s == canon and old_s in snap_dict:
            return snap_dict[old_s]
    return None


def fetch_url(url, timeout=25):
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 200 and len(r.content) > 200:
            return r.content
    except Exception:
        pass
    return None


def extract_first_csv(zip_bytes):
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return None
            return zf.read(csv_names[0]).decode("utf-8", errors="replace")
    except Exception:
        return None


def get_weekly_fridays(num_weeks=60):
    """Find the latest valid trading day (Fri/Thu/Wed/Tue) for each of the past num_weeks."""
    today = datetime.now(IST).date()
    days_since_fri = (today.weekday() - 4) % 7
    last_fri = today - timedelta(days=days_since_fri)

    weekly_data = []
    for w in range(num_weeks):
        target_fri = last_fri - timedelta(weeks=w)
        found = None
        for back in range(0, 4):
            dt = target_fri - timedelta(days=back)
            ymd = dt.strftime("%Y%m%d")
            url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
            raw = fetch_url(url)
            if raw:
                csv_text = extract_first_csv(raw)
                if csv_text and "FinInstrmTp" in csv_text[:500]:
                    found = (ymd, target_fri, dt, csv_text)
                    print(f"[{len(weekly_data)+1}/{num_weeks}] Fetched F&O Bhavcopy for {ymd} (week of {target_fri})")
                    time.sleep(0.35)
                    break
        if found:
            weekly_data.append(found)

    weekly_data.sort(key=lambda x: x[0])
    return weekly_data


def fetch_delivery_for_date(dt):
    dmy = dt.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
    raw = fetch_url(url, timeout=20)
    out = {}
    if not raw:
        return out
    text = raw.decode("utf-8", errors="replace")
    if "SYMBOL" not in text[:300] or "DELIV_PER" not in text[:300]:
        return out
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        cleaned = {k.strip(): (v.strip() if v else "") for k, v in r.items() if k}
        if cleaned.get("SERIES") != "EQ":
            continue
        sym = cleaned.get("SYMBOL", "").strip().upper()
        try:
            out[sym] = float(cleaned.get("DELIV_PER", "0"))
        except ValueError:
            pass
    return out


def load_classification_map(path="data/nse_classification.csv"):
    mapping = {}
    if not os.path.exists(path):
        return mapping
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return mapping
        fields = {fn.strip().lower(): fn for fn in reader.fieldnames if fn}
        sym_col = fields.get("symbol") or fields.get("tckrsymb") or reader.fieldnames[0]
        sec_col = fields.get("sector")
        ind_col = fields.get("industry")

        for row in reader:
            sym = str(row.get(sym_col, "") or "").strip().upper()
            if not sym:
                continue
            sector = str(row.get(sec_col, "") or "").strip() if sec_col else ""
            industry = str(row.get(ind_col, "") or "").strip() if ind_col else ""
            if sector and sector != "Unclassified" and industry and industry != "Unclassified":
                mapping[sym] = {"sector": sector, "industry": industry}

    # Ensure renamed/alias symbols inherit valid classification from their target or vice versa
    for old_sym, new_sym in SYMBOL_ALIASES.items():
        old_val = mapping.get(old_sym)
        new_val = mapping.get(new_sym)
        if new_val and not old_val:
            mapping[old_sym] = dict(new_val)
        elif old_val and not new_val:
            mapping[new_sym] = dict(old_val)
        elif new_val:
            mapping[old_sym] = dict(new_val)

    return mapping


def get_symbol_classification(sym, class_map):
    target = canonical_symbol(sym)
    for candidate in (sym, target):
        entry = class_map.get(candidate)
        if entry:
            sec = (entry.get("sector") or "").strip()
            ind = (entry.get("industry") or "").strip()
            if sec and sec != "Unclassified" and ind and ind != "Unclassified":
                return {"sector": sec, "industry": ind}

    # Built-in safety net for known renamed/new F&O tickers
    known_defaults = {
        "ICICIPRULI": {"sector": "Financial Services", "industry": "Life Insurance"},
        "ICICILIFE": {"sector": "Financial Services", "industry": "Life Insurance"},
        "LTIM": {"sector": "Information Technology", "industry": "IT Services & Consulting"},
        "LTM": {"sector": "Information Technology", "industry": "IT Services & Consulting"},
        "VMM": {"sector": "Consumer Services", "industry": "Diversified Retail"},
        "FORCEMOT": {"sector": "Automobile and Auto Components", "industry": "Passenger Vehicles"},
        "ENRIN": {"sector": "Capital Goods", "industry": "Heavy Electrical Equipment"},
    }
    return known_defaults.get(sym) or known_defaults.get(target) or {
        "sector": "Unclassified",
        "industry": "Unclassified",
    }


def parse_fo_snapshot(csv_text):
    reader = csv.reader(io.StringIO(csv_text))
    rows = list(reader)
    if len(rows) < 2:
        return {}
    hdr = [h.strip() for h in rows[0]]
    idx = {
        "inst": hdr.index("FinInstrmTp"),
        "sym": hdr.index("TckrSymb"),
        "exp": hdr.index("XpryDt"),
        "strk": hdr.index("StrkPric"),
        "opt": hdr.index("OptnTp"),
        "spot": hdr.index("UndrlygPric"),
        "close": hdr.index("ClsPric"),
        "oi": hdr.index("OpnIntrst"),
        "lot": hdr.index("NewBrdLotQty"),
    }

    by_sym = {}
    nifty_close = 0.0
    for r in rows[1:]:
        if len(r) <= max(idx.values()):
            continue
        inst = r[idx["inst"]].strip()
        sym = r[idx["sym"]].strip().upper()
        if inst == "IDF" and sym == "NIFTY" and nifty_close == 0:
            try:
                nifty_close = float(r[idx["spot"]] or r[idx["close"]] or 0)
            except ValueError:
                pass
            continue
        if not sym or inst not in ("STF", "STO"):
            continue
        try:
            exp = r[idx["exp"]].strip()
            strk = float(r[idx["strk"]] or 0)
            opt = r[idx["opt"]].strip()
            spot = float(r[idx["spot"]] or 0)
            close = float(r[idx["close"]] or 0)
            oi = float(r[idx["oi"]] or 0)
            lot = float(r[idx["lot"]] or 1)
        except ValueError:
            continue

        if sym not in by_sym:
            by_sym[sym] = {"spot": spot, "lot": lot, "futs": [], "opts": []}
        if spot > 0:
            by_sym[sym]["spot"] = spot
        if lot > 1:
            by_sym[sym]["lot"] = lot
        if inst == "STF":
            by_sym[sym]["futs"].append((exp, close, oi))
        else:
            by_sym[sym]["opts"].append((exp, strk, opt, close, oi))

    snap = {"__NIFTY__": nifty_close}
    for sym, item in by_sym.items():
        futs = sorted(item["futs"], key=lambda x: x[0])
        near_f = futs[0] if futs else ("", item["spot"], 0.0)
        next_f = futs[1] if len(futs) > 1 else ("", near_f[1], 0.0)
        tot_oi = near_f[2] + next_f[2]
        basis = ((near_f[1] - item["spot"]) / item["spot"]) * 100.0 if item["spot"] > 0 else 0.0

        near_exp = near_f[0]
        near_opts = [o for o in item["opts"] if not near_exp or o[0] == near_exp]
        tot_c, tot_p = 0.0, 0.0
        max_c, c_wall, max_p, p_wall = -1.0, 0.0, -1.0, 0.0
        for _, strk, opt, _, oi in near_opts:
            if opt == "CE":
                tot_c += oi
                if oi > max_c:
                    max_c, c_wall = oi, strk
            elif opt == "PE":
                tot_p += oi
                if oi > max_p:
                    max_p, p_wall = oi, strk

        oi_pcr = tot_p / tot_c if tot_c > 0 else 0.0
        p_share = (max_p / tot_p) * 100.0 if tot_p > 0 else 0.0
        c_share = (max_c / tot_c) * 100.0 if tot_c > 0 else 0.0
        c_headroom = ((c_wall - item["spot"]) / item["spot"]) * 100.0 if item["spot"] > 0 and c_wall > 0 else 0.0
        opt_lots = (tot_c + tot_p) / item["lot"] if item["lot"] > 0 else 0.0
        liq = "HIGH" if opt_lots >= 15000 else ("MED" if opt_lots >= 3000 else "THIN")

        snap[sym] = {
            "spot": item["spot"],
            "tot_oi": tot_oi,
            "basis": basis,
            "pcr": oi_pcr,
            "p_share": p_share,
            "c_share": c_share,
            "c_headroom": c_headroom,
            "liq": liq,
        }
    return snap


def classify_regime(p_chg, oi_chg):
    if p_chg > 0.5 and oi_chg > 2:
        return "Long Buildup"
    if p_chg > 0.5 and oi_chg < -2:
        return "Short Covering"
    if p_chg < -0.5 and oi_chg < -2:
        return "Long Unwinding"
    if p_chg < -0.5 and oi_chg > 2:
        return "Short Buildup"
    return "NEUTRAL"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def median_or_zero(vals):
    clean = [float(x) for x in vals if x is not None]
    return float(statistics.median(clean)) if clean else 0.0


def build_matrix_rows(meta_headers, matrix_dict, chronological_dates, max_weeks, include_parent=False, include_industry=False):
    selected_dates = chronological_dates[-max_weeks:]
    display_dates = list(reversed(selected_dates))
    headers = meta_headers + ["Latest", "4W Δ", "12W Δ", "Wks ≥ 70"] + display_dates
    rows_with_sort = []

    for key, entry in matrix_dict.items():
        if not key or key == "Unclassified":
            continue
        scores_by_dt = entry["scores"]
        chrono_vals = [scores_by_dt[dt] for dt in selected_dates if dt in scores_by_dt]
        n = len(chrono_vals)
        latest = chrono_vals[-1] if n > 0 else ""
        slope_4w = round(latest - chrono_vals[-4], 2) if n >= 4 and latest != "" else 0
        slope_12w = round(latest - chrono_vals[-12], 2) if n >= 12 and latest != "" else (
            round(latest - chrono_vals[0], 2) if n >= 2 and latest != "" else 0
        )
        wks_70 = sum(1 for v in chrono_vals if v >= 70)
        date_cells = [scores_by_dt.get(dt, "") for dt in display_dates]

        if include_parent and include_industry:
            meta = [key, entry["parent"], entry.get("industry", "Unclassified")]
        elif include_parent:
            meta = [key, entry["parent"]]
        elif include_industry:
            meta = [key, entry["parent"], entry.get("industry", "Unclassified")]
        else:
            meta = [key]

        rows_with_sort.append((
            latest if latest != "" else -1,
            meta + [latest, slope_4w, slope_12w, wks_70] + date_cells,
        ))

    rows_with_sort.sort(key=lambda x: x[0], reverse=True)
    return [headers] + [r[1] for r in rows_with_sort]


def main():
    weekly_raw = get_weekly_fridays(num_weeks=60)
    if len(weekly_raw) < 10:
        raise RuntimeError("Not enough historical weekly F&O files downloaded.")

    class_map = load_classification_map("data/nse_classification.csv")

    snaps = []
    delivs = []
    for ymd, fri_dt, trade_dt, csv_text in weekly_raw:
        snaps.append((ymd, fri_dt.strftime("%Y-%m-%d"), parse_fo_snapshot(csv_text)))
        delivs.append(fetch_delivery_for_date(trade_dt))
        time.sleep(0.2)

    latest_snap = snaps[-1][2] if snaps else {}
    latest_fno_syms = {k for k in latest_snap.keys() if k != "__NIFTY__"}

    out_rows = [[
        "Week_Date", "Symbol", "Stock_Score", "Is_Bullish",
        "OI_20D_Delta", "Price_20D_Delta", "OI_PCR", "PCR_5D_Delta", "Confirmation_Tag",
        "FnO_Status"
    ]]

    sec_matrix = {}
    ind_matrix = {}
    stk_matrix = {}
    scored_weeks = []

    start_idx = max(4, len(snaps) - 52)
    for i in range(start_idx, len(snaps)):
        ymd, wk_iso, cur = snaps[i]
        scored_weeks.append(wk_iso)

        _, _, prev1 = snaps[i - 1]
        _, _, prev4 = snaps[i - 4]
        _, _, prev8 = snaps[max(0, i - 8)]

        nifty_now = cur.get("__NIFTY__", 0)
        nifty_8w = prev8.get("__NIFTY__", 0)
        nifty_ret = ((nifty_now - nifty_8w) / nifty_8w) * 100.0 if nifty_8w > 0 else 0.0

        deliv_cur = delivs[i]
        week_stocks = []

        for sym, d in sorted(cur.items()):
            if sym == "__NIFTY__":
                continue
            p1 = _lookup_snap(prev1, sym)
            p4 = _lookup_snap(prev4, sym)
            p8 = _lookup_snap(prev8, sym)

            oi_5d = ((d["tot_oi"] - p1["tot_oi"]) / p1["tot_oi"]) * 100.0 if (p1 and p1["tot_oi"] > 0) else 0.0
            oi_20d = ((d["tot_oi"] - p4["tot_oi"]) / p4["tot_oi"]) * 100.0 if (p4 and p4["tot_oi"] > 0) else 0.0
            pr_5d = ((d["spot"] - p1["spot"]) / p1["spot"]) * 100.0 if (p1 and p1["spot"] > 0) else 0.0
            pr_20d = ((d["spot"] - p4["spot"]) / p4["spot"]) * 100.0 if (p4 and p4["spot"] > 0) else 0.0
            stk_ret_8w = ((d["spot"] - p8["spot"]) / p8["spot"]) * 100.0 if (p8 and p8["spot"] > 0) else pr_20d
            rs_spread = stk_ret_8w - nifty_ret

            reg5 = classify_regime(pr_5d, oi_5d)
            reg20 = classify_regime(pr_20d, oi_20d)
            pcr_5d = (d["pcr"] - p1["pcr"]) if p1 else 0.0
            basis_5d = (d["basis"] - p1["basis"]) if p1 else 0.0

            p_cash = clamp(12.5 + rs_spread * 0.8, 0, 25)

            r20_map = {"Long Buildup": 13, "Short Covering": 9, "NEUTRAL": 5, "Long Unwinding": 2, "Short Buildup": 0}
            r5_map = {"Long Buildup": 7, "Short Covering": 5, "NEUTRAL": 3, "Long Unwinding": 1, "Short Buildup": 0}
            p_fut = clamp(
                r20_map.get(reg20, 5) + r5_map.get(reg5, 3)
                + (3 if basis_5d > 0.05 else (2 if d["basis"] > 0 else 0))
                + clamp(oi_20d / 10.0, 0, 2),
                0, 25
            )

            p_opt = 4
            if d["p_share"] >= 25:
                p_opt += 5
            elif d["p_share"] >= 18:
                p_opt += 3
            if d["c_headroom"] >= 6:
                p_opt += 7
            elif d["c_headroom"] >= 3:
                p_opt += 4
            if d["c_share"] < 18:
                p_opt += 4
            if pcr_5d > 0.03:
                p_opt += 5
            elif d["pcr"] >= 0.70:
                p_opt += 3
            p_opt = clamp(p_opt, 0, 25)

            dp = deliv_cur.get(sym) if sym in deliv_cur else deliv_cur.get(canonical_symbol(sym), 0.0)
            dp = dp or 0.0
            p_deliv = clamp((dp - 15.0) / 3.0, 3, 15) if dp > 0 else 7.5

            p_risk = 6 + (4 if d["liq"] == "HIGH" else (2.5 if d["liq"] == "MED" else 1))

            score = round(p_cash + p_fut + p_opt + p_deliv + p_risk)
            tag = "CONFIRMED"
            if reg5 in ("Long Unwinding", "Short Buildup"):
                tag = "UNWINDING"
            elif d["liq"] != "THIN" and d["c_headroom"] < 3.0 and d["c_share"] >= 15:
                tag = "CAPPED / CALL WALL"

            is_bull = 1 if ((reg20 in ("Long Buildup", "Short Covering") or pr_20d > 2) and tag == "CONFIRMED") else 0
            fno_status = "ACTIVE" if sym in latest_fno_syms else "EXITED_FNO"

            out_rows.append([
                ymd, sym, score, is_bull,
                round(oi_20d, 2), round(pr_20d, 2), round(d["pcr"], 2), round(pcr_5d, 2), tag,
                fno_status
            ])

            cls = get_symbol_classification(sym, class_map)
            stk_entry = stk_matrix.setdefault(
                sym, {"parent": cls["sector"], "industry": cls["industry"], "scores": {}}
            )
            stk_entry["parent"] = cls["sector"]
            stk_entry["industry"] = cls["industry"]
            stk_entry["scores"][wk_iso] = score

            week_stocks.append({
                "sym": sym,
                "sector": cls["sector"],
                "industry": cls["industry"],
                "is_bull": is_bull,
                "tag": tag,
                "oi_20d": oi_20d,
                "pr_20d": pr_20d,
                "pcr": d["pcr"],
                "pcr_5d": pcr_5d,
                "deliv": dp,
            })

        for group_key, target_mat, include_parent in [
            ("sector", sec_matrix, False),
            ("industry", ind_matrix, True),
        ]:
            grouped = {}
            for s in week_stocks:
                gk = s[group_key] or "Unclassified"
                if gk == "Unclassified":
                    continue
                grouped.setdefault(gk, {"parent": s["sector"], "items": []})["items"].append(s)

            for gk, gdata in grouped.items():
                items = gdata["items"]
                cnt = len(items)
                breadth_pct = (sum(1 for x in items if x["is_bull"]) / cnt) * 100.0 if cnt > 0 else 0.0
                med_oi_20d = median_or_zero([x["oi_20d"] for x in items])
                med_pr_20d = median_or_zero([x["pr_20d"] for x in items])
                dom_reg = classify_regime(med_pr_20d, med_oi_20d)
                med_pcr = median_or_zero([x["pcr"] for x in items])
                med_pcr_5d = median_or_zero([x["pcr_5d"] for x in items])
                leader_density = (sum(1 for x in items if x["tag"] == "CONFIRMED") / cnt) * 100.0 if cnt > 0 else 0.0
                deliv_vals = [x["deliv"] for x in items if x["deliv"] > 0]
                avg_deliv = statistics.mean(deliv_vals) if deliv_vals else 35.0

                p_breadth = clamp((breadth_pct / 100.0) * 18.0, 0.0, 18.0) + 6.0
                reg_pts = {"Long Buildup": 15, "Short Covering": 11, "NEUTRAL": 6, "Long Unwinding": 2, "Short Buildup": 0}.get(dom_reg, 6)
                p_fut = reg_pts + clamp(5.0 + (med_oi_20d / 4.0), 0.0, 10.0)
                pcr_pts = 12 if (0.70 <= med_pcr <= 1.25) else (8 if med_pcr >= 0.55 else 4)
                p_opt = pcr_pts + clamp(4.0 + (med_pcr_5d * 40.0), 0.0, 8.0)
                p_leader = clamp((leader_density / 50.0) * 15.0, 0.0, 15.0)
                p_health = 5.0 + clamp((avg_deliv - 25.0) / 8.0, 0.0, 5.0)

                g_score = round(p_breadth + p_fut + p_opt + p_leader + p_health)
                g_entry = target_mat.setdefault(gk, {"parent": gdata["parent"], "scores": {}})
                g_entry["parent"] = gdata["parent"]
                g_entry["scores"][wk_iso] = g_score

    with open("data/backfill_weekly_stocks.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out_rows)

    sec_csv = build_matrix_rows(["Sector"], sec_matrix, scored_weeks, 52, include_parent=False)
    ind_csv = build_matrix_rows(["Industry", "Parent Sector"], ind_matrix, scored_weeks, 52, include_parent=True)
    stk_csv = build_matrix_rows(
        ["Symbol", "Sector", "Industry"],
        stk_matrix,
        scored_weeks,
        52,
        include_parent=False,
        include_industry=True,
    )

    with open("data/weekly_score_sector.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(sec_csv)
    with open("data/weekly_score_industry.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(ind_csv)
    with open("data/weekly_score_stocks.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(stk_csv)

    print(
        f"Backfill complete: {len(scored_weeks)} weeks across "
        f"{len(sec_matrix)} sectors, {len(ind_matrix)} industries, and {len(stk_matrix)} stocks."
    )


if __name__ == "__main__":
    main()
