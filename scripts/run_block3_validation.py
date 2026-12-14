import csv
import math
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from build_modified_pcr_3y import run_put_wall_breach_test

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


def main(csv_path="data/fno_history_3y.csv"):
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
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
                "Put_Wall_K": float(row.get("Put_Wall_K") or 0.0),
                "D_Put_Sigma": float(row.get("D_Put_Sigma") or 0.0),
                "Logit_Lt": float(row.get("Logit_Lt") or 0.0),
                "Cap_Score": float(row.get("Capital_Commitment_Score") or 50.0),
                "Block3_Score": float(row.get("Block3_Score") or 50.0),
                "Composite_Score": float(row.get("Composite_Score") or 50.0),
                "Ban_Flag": str(row.get("Ban_Flag") or "NORMAL").strip().upper(),
            })

    # Deduplicate by Date per canonical symbol (preferring newest/non-zero Spot)
    for sym, rows in list(by_sym.items()):
        dedup = {}
        for r in rows:
            dt = r["Date"]
            if dt not in dedup or (dedup[dt]["Spot"] <= 0 and r["Spot"] > 0):
                dedup[dt] = r
        by_sym[sym] = sorted(dedup.values(), key=lambda x: x["Date"])

    # A. Put-wall breach test (5D and 20D)
    wall_res = run_put_wall_breach_test(by_sym, horizons=(5, 20))
    print("=== A. PUT-WALL BREACH TEST (CLOSE < PUT WALL K) ===")
    print("Unconditional breach rates:", wall_res["unconditional_breach_rate"])
    for b_name, st in wall_res["buckets"].items():
        print(
            f"  {b_name:22s} | n={st['count']:6d} | "
            f"5D={st['breach_5d']} | 20D={st['breach_20d']}"
        )

    # B. Correlation between Block 1 and Block 3
    b1_all, b3_all = [], []
    for rows in by_sym.values():
        for r in rows:
            b1_all.append(r["Logit_Lt"])
            b3_all.append(r["Block3_Score"])
    corr_1_3 = _spearman_ic(b1_all, b3_all)
    print("\n=== B. REDUNDANCY CHECK (BLOCK 1 vs BLOCK 3) ===")
    print(f"  Spearman corr(Block1_Logit, Block3_Score) = {round(corr_1_3, 4) if corr_1_3 is not None else 'N/A'} (keep < 0.50)")

    # C. Forward 5D & 20D Rank IC and Top-minus-Bottom Decile Spread (non-BAN)
    print("\n=== C. FORWARD RANK IC & DECILE SPREAD (NON-BAN) ===")
    metrics = [
        ("Block1_Logit", "Logit_Lt"),
        ("Block2_Cap", "Cap_Score"),
        ("Block3_Walls", "Block3_Score"),
        ("Composite", "Composite_Score"),
    ]
    for h in (5, 20):
        print(f"-- Horizon: {h}D --")
        for label, key in metrics:
            xs, ys = [], []
            for rows in by_sym.values():
                s_rows = sorted(rows, key=lambda x: x["Date"])
                for i in range(len(s_rows) - h):
                    if s_rows[i]["Ban_Flag"] == "BAN":
                        continue
                    s0 = s_rows[i]["Spot"]
                    sh = s_rows[i + h]["Spot"]
                    if s0 > 0 and sh > 0:
                        xs.append(s_rows[i][key])
                        ys.append(math.log(sh / s0))
            ic = _spearman_ic(xs, ys)
            bot, top, spr = _decile_spread(xs, ys)
            ic_s = f"{ic:+.4f}" if ic is not None else "N/A"
            spr_s = f"{spr*100:+.2f}%" if spr is not None else "N/A"
            print(f"  {label:14s} | IC={ic_s} | Top-Bot Decile={spr_s} | n={len(xs)}")


if __name__ == "__main__":
    main()
