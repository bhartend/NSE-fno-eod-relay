import csv
import io
from pathlib import Path
import re
import time
import requests

CLASSIFICATION_PATH = Path("data/nse_classification.csv")
LIFECYCLE_PATH = Path("data/fno_lifecycle_status.csv")
BHAVCOPY_CANDIDATES = [
    Path("data/latest_fo_bhavcopy.csv"),
    Path("data/fno_bhavcopy_latest.csv"),
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
    "Accept": "application/json, text/csv, */*",
    "Referer": "https://www.nseindia.com/",
}

SYMBOL_ALIASES: dict[str, str] = {
    "ICICIPRULI": "ICICILIFE",
    "LTIM": "LTM",
}

# Granular NSE-style Sector & Industry mapping keyed by symbol
SYMBOL_OVERRIDES: dict[str, tuple[str, str, str, str]] = {
    # (Macro, Sector, Industry, Basic Industry)
    "360ONE": ("Financial Services", "Financial Services", "Capital Markets", "Wealth Management"),
    "ABCAPITAL": ("Financial Services", "Financial Services", "Financial Technology (Fintech)", "Financial Institution"),
    "ANGELONE": ("Financial Services", "Financial Services", "Capital Markets", "Stockbroking & Allied"),
    "AUBANK": ("Financial Services", "Financial Services", "Banks", "Private Sector Bank"),
    "AXISBANK": ("Financial Services", "Financial Services", "Banks", "Private Sector Bank"),
    "BANDHANBNK": ("Financial Services", "Financial Services", "Banks", "Private Sector Bank"),
    "BAJAJ-AUTO": ("Consumer Discretionary", "Automobile and Auto Components", "Automobiles", "2/3 Wheelers"),
    "ATHERENERG": ("Consumer Discretionary", "Automobile and Auto Components", "Automobiles", "2/3 Wheelers"),
    "ASHOKLEY": ("Consumer Discretionary", "Automobile and Auto Components", "Automobiles", "Commercial Vehicles"),
    "FORCEMOT": ("Consumer Discretionary", "Automobile and Auto Components", "Automobiles", "Passenger Vehicles"),
    "ABB": ("Industrials", "Capital Goods", "Industrial Manufacturing", "Heavy Electrical Equipment"),
    "ENRIN": ("Industrials", "Capital Goods", "Electrical Equipment", "Heavy Electrical Equipment"),
    "APARINDS": ("Industrials", "Capital Goods", "Electrical Equipment", "Cables - Power and Telecom"),
    "APLAPOLLO": ("Industrials", "Capital Goods", "Industrial Products", "Iron & Steel Products"),
    "ASTRAL": ("Industrials", "Capital Goods", "Industrial Products", "Plastic Products - Industrial"),
    "AMBER": ("Consumer Discretionary", "Consumer Durables", "Consumer Durables", "Consumer Electronics"),
    "ASIANPAINT": ("Consumer Discretionary", "Consumer Durables", "Consumer Durables", "Paints"),
    "AMBUJACEM": ("Commodities", "Construction Materials", "Cement & Cement Products", "Cement & Cement Products"),
    "ADANIPORTS": ("Services", "Services", "Transport Infrastructure", "Port & Port Services"),
    "ADANIENT": ("Commodities", "Metals & Mining", "Diversified Metals", "Diversified Metals"),
    "ADANIENSOL": ("Utilities", "Power", "Power", "Power Transmission"),
    "ADANIGREEN": ("Utilities", "Power", "Power", "Power Generation"),
    "ADANIPOWER": ("Utilities", "Power", "Power", "Power Generation"),
    "ALKEM": ("Healthcare", "Healthcare", "Pharmaceuticals", "Pharmaceuticals"),
    "APOLLOHOSP": ("Healthcare", "Healthcare", "Healthcare Services", "Hospital"),
    "AUROPHARMA": ("Healthcare", "Healthcare", "Pharmaceuticals", "Pharmaceuticals"),
    "ACUTAAS": ("Healthcare", "Healthcare", "Pharmaceuticals", "Pharmaceuticals"),
    "VMM": ("Consumer Discretionary", "Consumer Services", "Retailing", "Diversified Retail"),
    "ICICIPRULI": ("Financial Services", "Financial Services", "Insurance", "Life Insurance"),
    "ICICILIFE": ("Financial Services", "Financial Services", "Insurance", "Life Insurance"),
    "LTIM": ("Information Technology", "Information Technology", "IT Services", "IT Consulting & Software"),
    "LTM": ("Information Technology", "Information Technology", "IT Services", "IT Consulting & Software"),
}

# Fallback mapping when a symbol isn't explicitly listed in SYMBOL_OVERRIDES
BROAD_BUCKET_MAP: dict[str, tuple[str, str, str, str]] = {
    "Financial Services": ("Financial Services", "Financial Services", "Finance", "Other Financial Services"),
    "Capital Goods": ("Industrials", "Capital Goods", "Industrial Manufacturing", "Industrial Machinery"),
    "Automobile and Auto Components": ("Consumer Discretionary", "Automobile and Auto Components", "Auto Components", "Auto Components & Equipments"),
    "Healthcare": ("Healthcare", "Healthcare", "Pharmaceuticals & Biotechnology", "Pharmaceuticals"),
    "Consumer Durables": ("Consumer Discretionary", "Consumer Durables", "Consumer Durables", "Household Appliances"),
    "Construction Materials": ("Commodities", "Construction Materials", "Cement & Cement Products", "Cement"),
    "Power": ("Utilities", "Power", "Power", "Integrated Power Utilities"),
    "Metals & Mining": ("Commodities", "Metals & Mining", "Non - Ferrous Metals", "Diversified Metals"),
    "Services": ("Services", "Services", "Transport Services", "Logistics Solution Provider"),
    "Information Technology": ("Information Technology", "Information Technology", "IT - Software", "Software Products"),
    "Chemicals": ("Commodities", "Chemicals", "Specialty Chemicals", "Specialty Chemicals"),
    "Oil Gas & Consumable Fuels": ("Energy", "Oil, Gas & Consumable Fuels", "Petroleum Products", "Refineries & Marketing"),
    "Fast Moving Consumer Goods": ("Fast Moving Consumer Goods", "Fast Moving Consumer Goods", "Diversified FMCG", "Packaged Foods"),
    "Realty": ("Consumer Discretionary", "Realty", "Residential, Commercial Projects", "Real Estate Development"),
    "Textiles": ("Consumer Discretionary", "Textiles & Apparels", "Other Textile Products", "Textile Products"),
    "Telecommunication": ("Telecommunication", "Telecommunication", "Telecom - Services", "Telecom Services"),
}

BROAD_BUCKET_LOOKUP: dict[str, tuple[str, str, str, str]] = {
    k.lower(): v for k, v in BROAD_BUCKET_MAP.items()
}

NSE_INDEX_CSVS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
]
EQUITY_L_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"


def canonical_symbol(sym: str) -> str:
    s = (sym or "").strip().upper()
    return SYMBOL_ALIASES.get(s, s)


def normalize_name(name: str) -> str:
    s = re.sub(r"\b(LIMITED|LTD|INDIA|COMPANY|CO|CORPORATION|CORP)\b", "", str(name or "").upper())
    return re.sub(r"[^A-Z0-9]", "", s)


def create_nse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=15)
    except Exception:
        pass
    return s


def fetch_index_industries(session: requests.Session) -> dict[str, str]:
    found: dict[str, str] = {}
    for url in NSE_INDEX_CSVS:
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200:
                for row in csv.DictReader(r.text.splitlines()):
                    norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k}
                    sym = norm.get("symbol", "").upper()
                    ind = norm.get("industry", "")
                    if sym and ind and sym not in found:
                        found[sym] = ind
        except Exception:
            pass
    return found


def fetch_equity_master(session: requests.Session) -> dict[str, dict[str, str]]:
    by_sym: dict[str, dict[str, str]] = {}
    try:
        r = session.get(EQUITY_L_URL, timeout=20)
        if r.status_code == 200:
            reader = csv.DictReader(io.StringIO(r.text))
            for row in reader:
                cleaned = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k}
                sym = cleaned.get("SYMBOL", "").upper()
                name = cleaned.get("NAME OF COMPANY", "")
                isin = cleaned.get("ISIN NUMBER", "").upper()
                if sym:
                    by_sym[sym] = {"symbol": sym, "name": name, "isin": isin}
    except Exception:
        pass
    return by_sym


def load_lifecycle_map() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not LIFECYCLE_PATH.exists():
        return out
    try:
        with LIFECYCLE_PATH.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k}
                sym = (norm.get("symbol") or "").upper()
                if not sym:
                    continue
                canon = (norm.get("canonical_symbol") or norm.get("canonical symbol") or canonical_symbol(sym)).upper()
                status = (norm.get("fno_status") or norm.get("fno status") or norm.get("status") or "ACTIVE").upper()
                out[sym] = {"canonical_symbol": canon, "fno_status": status}
    except Exception:
        pass
    return out


def fetch_nse_quote_industry(session: requests.Session, sym: str) -> tuple[str, str, str] | None:
    try:
        r = session.get(f"https://www.nseindia.com/api/quote-equity?symbol={sym}", timeout=12)
        if r.status_code == 200:
            data = r.json()
            info = data.get("industryInfo", {}) or {}
            meta = data.get("info", {}) or {}
            sector = (info.get("sector") or info.get("macro") or "").strip()
            industry = (info.get("basicIndustry") or info.get("industry") or "").strip()
            company = (meta.get("companyName") or sym).strip()
            if sector and industry:
                return company, sector, industry
    except Exception:
        pass
    return None


def get_bhavcopy_symbols() -> list[str]:
    syms: set[str] = set()
    for path in BHAVCOPY_CANDIDATES:
        if path.exists():
            with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    inst = (row.get("FinInstrmTp") or "").strip()
                    sym = (row.get("TckrSymb") or "").strip().upper()
                    if sym and inst in ("STF", "STO"):
                        syms.add(sym)
            if syms:
                break
    return sorted(syms)


def resolve_classification(
    sym: str,
    current_row: dict[str, str],
    index_ind: dict[str, str],
    eq_by_sym: dict[str, dict[str, str]],
    isin_to_class: dict[str, tuple[str, str, str, str]],
    name_to_class: dict[str, tuple[str, str, str, str]],
    sym_to_class: dict[str, tuple[str, str, str, str]],
    session: requests.Session,
) -> tuple[str, str, str, str]:
    canon = canonical_symbol(sym)
    for key in (sym, canon):
        if key in SYMBOL_OVERRIDES:
            return SYMBOL_OVERRIDES[key]
        if key in sym_to_class:
            return sym_to_class[key]

    eq_info = eq_by_sym.get(sym) or eq_by_sym.get(canon) or {}
    isin = (current_row.get("ISIN") or eq_info.get("isin") or "").strip().upper()
    comp_name = (current_row.get("Company Name") or eq_info.get("name") or "").strip()

    if isin and isin in isin_to_class:
        return isin_to_class[isin]

    norm_name = normalize_name(comp_name)
    if norm_name and norm_name in name_to_class:
        return name_to_class[norm_name]

    seed = (
        index_ind.get(sym)
        or index_ind.get(canon)
        or (current_row.get("Industry") or "").strip()
        or (current_row.get("Sector") or "").strip()
        or (current_row.get("Macro") or "").strip()
    )

    if seed and seed.strip().lower() in BROAD_BUCKET_LOOKUP:
        return BROAD_BUCKET_LOOKUP[seed.strip().lower()]

    if not seed or seed.strip().lower() == "unclassified":
        api_res = fetch_nse_quote_industry(session, canon or sym)
        time.sleep(0.25)
        if api_res:
            _, api_sec, api_ind = api_res
            return (api_sec, api_sec, api_ind, api_ind)

    macro = (current_row.get("Macro") or "").strip()
    sector = (current_row.get("Sector") or "").strip()
    industry = seed if (seed and seed.strip().lower() != "unclassified") else "Diversified"
    basic_industry = (current_row.get("Basic Industry") or "").strip() or industry

    if not macro or macro == industry:
        macro = sector if sector and sector != industry else "Diversified"
    if not sector or sector == industry:
        sector = macro if macro != "Diversified" else industry

    return (macro, sector, industry, basic_industry)


def main() -> None:
    if not CLASSIFICATION_PATH.exists():
        raise FileNotFoundError(f"Missing {CLASSIFICATION_PATH}")

    with CLASSIFICATION_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or ["Symbol", "Macro", "Sector", "Industry", "Basic Industry"])
        rows = list(reader)

    lifecycle_map = load_lifecycle_map()
    session = create_nse_session()
    index_ind = fetch_index_industries(session)
    eq_by_sym = fetch_equity_master(session)

    isin_to_class: dict[str, tuple[str, str, str, str]] = {}
    name_to_class: dict[str, tuple[str, str, str, str]] = {}
    sym_to_class: dict[str, tuple[str, str, str, str]] = dict(SYMBOL_OVERRIDES)

    for r in rows:
        s = (r.get("Symbol") or "").strip().upper()
        if not s:
            continue
        isin = (r.get("ISIN") or eq_by_sym.get(s, {}).get("isin") or "").strip().upper()
        cname = (r.get("Company Name") or eq_by_sym.get(s, {}).get("name") or "").strip()
        if s in SYMBOL_OVERRIDES:
            val = SYMBOL_OVERRIDES[s]
            sym_to_class[s] = val
            sym_to_class[canonical_symbol(s)] = val
            if isin:
                isin_to_class[isin] = val
            if cname:
                name_to_class[normalize_name(cname)] = val
        else:
            sec = (r.get("Sector") or "").strip()
            ind = (r.get("Industry") or "").strip()
            if sec and ind and sec.lower() != "unclassified" and ind.lower() != "unclassified":
                mac = (r.get("Macro") or sec).strip()
                bind = (r.get("Basic Industry") or ind).strip()
                val = (mac, sec, ind, bind)
                sym_to_class.setdefault(s, val)
                if isin:
                    isin_to_class.setdefault(isin, val)
                if cname:
                    name_to_class.setdefault(normalize_name(cname), val)

    existing_syms = {(r.get("Symbol") or "").strip().upper() for r in rows}
    bhav_syms = set(get_bhavcopy_symbols())
    for bhav_sym in sorted(bhav_syms):
        if bhav_sym not in existing_syms:
            eq_info = eq_by_sym.get(bhav_sym, {})
            new_row = {col: "" for col in fieldnames}
            new_row["Symbol"] = bhav_sym
            if "Company Name" in new_row:
                new_row["Company Name"] = eq_info.get("name", bhav_sym)
            if "ISIN" in new_row:
                new_row["ISIN"] = eq_info.get("isin", "")
            rows.append(new_row)
            existing_syms.add(bhav_sym)

    updated = 0
    for row in rows:
        sym = (row.get("Symbol") or "").strip().upper()
        if not sym:
            continue

        if "Company Name" in row and not (row.get("Company Name") or "").strip():
            row["Company Name"] = (eq_by_sym.get(sym) or eq_by_sym.get(canonical_symbol(sym)) or {}).get("name", sym)

        macro, sector, industry, basic_industry = resolve_classification(
            sym, row, index_ind, eq_by_sym, isin_to_class, name_to_class, sym_to_class, session
        )
        canon = canonical_symbol(sym)
        lc = lifecycle_map.get(sym) or lifecycle_map.get(canon) or {}
        status = lc.get("fno_status") or ("ACTIVE" if (sym in bhav_syms or canon in bhav_syms) else "TRACKED")

        new_vals = {
            "Macro": macro,
            "Sector": sector,
            "Industry": industry,
            "Basic Industry": basic_industry,
            "Canonical Symbol": canon,
            "FnO Status": status,
            "FnO_Status": status,
        }

        changed = False
        for col, val in new_vals.items():
            if col in fieldnames and (row.get(col) or "") != val:
                row[col] = val
                changed = True
        if changed:
            updated += 1

    tmp_path = CLASSIFICATION_PATH.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(CLASSIFICATION_PATH)

    print(f"Updated {updated} rows in {CLASSIFICATION_PATH}")


if __name__ == "__main__":
    main()
