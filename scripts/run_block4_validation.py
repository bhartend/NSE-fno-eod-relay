import csv
import math
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_modified_pcr_3y import compute_cash_delivery_block4

SYMBOL_ALIASES = {
    "ICICIPRULI": "ICICILIFE",
    "LTIM": "LTM",
}
LIFECYCLE_PATH = "data/fno_lifecycle_status.csv"


def _canonical_symbol(sym):
    s = str(sym or "").strip().upper()
    return SYMBOL_ALIASES.get(s, s)


def _load_lifecycle_map(path=LIFECYCLE_PATH):
    out = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k}
                sym = str(norm.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                canon = str(norm.get("canonical_symbol") or norm.get("canonical symbol") or _canonical_symbol(sym)).strip().upper()
                status = str(norm.get("fno_status") or norm.get("fno status") or norm.get("status") or "ACTIVE").strip().upper()
                out[sym] = {"canonical_symbol": canon, "fno_status": status}
    except Exception:
        pass
    return out


def _mean(vals):
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return (sum(clean) / len(clean)) if clean else None


def _spearman_ic(xs, ys):
    n = len(xs)
    if n < 10:
        return None

    def _ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = math.sqrt(
        sum((rx[i] - mx) ** 2 for i in range(n))
        * sum((ry[i] - my) ** 2 for i in range(n))
    )
    return (num / den) if den > 1e-12 else 0.0


def _decile_spread(scores, fwd_rets):
    pairs = [(s, r) for s, r in zip(scores, fwd_rets) if s is not None and r is not None]
    if len(pairs) < 50:
        return None, None, None
    pairs.sort(key=lambda x: x[0])
    k = max(1, len(pairs) // 10)
    bottom = _mean([r for _, r in pairs[:k]])
    top = _mean([r for _, r in pairs[-k:]])
    spread = (top - bottom) if (top is not None and bottom is not None) else None
    return bottom, top, spread


def _load_deliv_history(deliv_dir="data/deliv_history"):
    by_sym = {}
    if not os.path.isdir(deliv_dir):
        return by_sym
    for fname in sorted(os.listdir(deliv_dir)):
        if not (fname.startswith("deliv_") and fname.endswith(".csv")):
            continue
        ymd = fname[6:14]
        with open(os.path.join(deliv_dir, fname), "r", encoding="utf-8", errors="replace", newline="") as f:
            for r in csv.DictReader(f):
                raw_sym = str(r.get("Symbol", "") or "").strip().upper()
                if not raw_sym:
                    continue
                sym = _canonical_symbol(raw_sym)
                try:
                    dp = float(r.get("Deliv_Per", 0.0) or 0.0)
                    trd_q = float(r.get("TTL_TRD_QTY", 0.0) or 0.0)
                    deliv_q = float(r.get("DELIV_QTY", 0.0) or 0.0)
                    turn_l = float(r.get("TURNOVER_LACS", 0.0) or 0.0)
                    close_p = float(r.get("Close", 0.0) or 0.0)
                except ValueError:
                    continue
                by_sym.setdefault(sym, []).append({
                    "date": ymd,
                    "raw_symbol": raw_sym,
                    "close": close_p,
                    "deliv_per": dp,
                    "trd_qty": trd_q,
                    "deliv_qty": deliv_q,
                    "turnover": turn_l * 1e5 if turn_l > 0 else trd_q * close_p,
                    "is_expiry": False,
                    "is_rebalance": False,
                    "is_event": False,
                })
    for sym, rows in list(by_sym.items()):
        dedup = {}
        for r in rows:
            dt = r["date"]
            if dt not in dedup or (dedup[dt]["close"] <= 0 and r["close"] > 0):
                dedup[dt] = r
        by_sym[sym] = sorted(dedup.values(), key=lambda x: x["date"])
    return by_sym


def main(csv_path="data/fno_history_3y.csv"):
    if not os.path.exists(csv_path):
        print(f"Missing {csv_path}")
        return

    lifecycle_map = _load_lifecycle_map()
    by_sym = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            raw_sym = str(row.get("Symbol") or "").strip().upper()
            dt = str(row.get("Date") or "").strip()
            if not raw_sym or not dt:
                continue
            sym = _canonical_symbol(raw_sym)
            lc = lifecycle_map.get(raw_sym) or lifecycle_map.get(sym) or {}
            status = lc.get("fno_status", "ACTIVE")
            by_sym.setdefault(sym, []).append({
                "Date": dt,
                "Raw_Symbol": raw_sym,
                "FnO_Status": status,
                "Spot": float(row.get("Spot") or 0.0),
                "Vol_21D": float(row.get("Vol_21D") or 0.068),
                "Logit_Lt": float(row.get("Logit_Lt") or 0.0),
                "Cap_Score": float(row.get("Capital_Commitment_Score") or 50.0),
                "Block3_Score": float(row.get("Block3_Score") or 50.0),
                "Ban_Flag": str(row.get("Ban_Flag") or "NORMAL").strip().upper(),
            })

    for sym, rows in list(by_sym.items()):
        dedup = {}
        for r in rows:
            dt = r["Date"]
            if dt not in dedup or (dedup[dt]["Spot"] <= 0 and r["Spot"] > 0):
                dedup[dt] = r
        by_sym[sym] = sorted(dedup.values(), key=lambda x: x["Date"])

    deliv_by_sym = _load_deliv_history("data/deliv_history")
    variants = [
        ("B4_Dir_WithDownBonus", True, True),
        ("B4_Dir_NoDownBonus", False, True),
        ("B4_NoDir_WithDownBonus", True, False),
    ]

    for name, allow_down, use_dir in variants:
        print(f"\n=== {name} ===")
        b1_v, b2_v, b3_v, b4_v = [], [], [], []
        for sym, rows in by_sym.items():
            s_rows = sorted(rows, key=lambda x: x["Date"])
            d_rows = deliv_by_sym.get(sym, [])
            for i, r in enumerate(s_rows):
                if r["Ban_Flag"] == "BAN":
                    continue
                dt = r["Date"]
                sub_d = [x for x in d_rows if x["date"] <= dt][-65:]
                s0 = r["Spot"]
                s5 = s_rows[i - 5]["Spot"] if i >= 5 else s0
                sig_d = max(1e-5, (r["Vol_21D"] / math.sqrt(21.0)) if r["Vol_21D"] > 0 else 0.015)

                b4_res = compute_cash_delivery_block4(
                    deliv_history_rows=sub_d,
                    spot_today=s0,
                    spot_5d_ago=s5,
                    shared_sigma_d=sig_d,
                    allow_low_deliv_down_bonus=allow_down,
                    exclude_events_from_baseline=True,
                )
                score = b4_res["Block4_Score"] if use_dir else (50.0 + 40.0 * max(-1.0, min(1.0, b4_res["Deliv_Z"] / 2.0)) * b4_res["Lambda4_Damper"])
                r[f"_sc_{name}"] = score
                b1_v.append(r["Logit_Lt"])
                b2_v.append(r["Cap_Score"])
                b3_v.append(r["Block3_Score"])
                b4_v.append(score)

        print(f"  Corr(B1, B4)={_spearman_ic(b1_v, b4_v)} | Corr(B2, B4)={_spearman_ic(b2_v, b4_v)} | Corr(B3, B4)={_spearman_ic(b3_v, b4_v)}")

        for h in (5, 20):
            xs, ys = [], []
            for sym, rows in by_sym.items():
                s_rows = sorted(rows, key=lambda x: x["Date"])
                for i in range(len(s_rows) - h):
                    if s_rows[i]["Ban_Flag"] == "BAN" or f"_sc_{name}" not in s_rows[i]:
                        continue
                    sp0 = s_rows[i]["Spot"]
                    sph = s_rows[i + h]["Spot"]
                    if sp0 > 0 and sph > 0:
                        xs.append(s_rows[i][f"_sc_{name}"])
                        ys.append(math.log(sph / sp0))
            ic = _spearman_ic(xs, ys)
            _, _, spr = _decile_spread(xs, ys)
            print(f"  Horizon {h:2d}D | IC={f'{ic:+.4f}' if ic is not None else 'N/A'} | Top-Bot Decile={f'{spr*100:+.2f}%' if spr is not None else 'N/A'} | n={len(xs)}")


if __name__ == "__main__":
    main()
