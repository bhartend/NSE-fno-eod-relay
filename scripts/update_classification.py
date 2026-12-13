import csv
from pathlib import Path
import requests

CLASSIFICATION_PATH = Path("data/nse_classification.csv")

# Granular NSE-style Sector & Industry mapping keyed by broad bucket or symbol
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
    "ABB": ("Industrials", "Capital Goods", "Industrial Manufacturing", "Heavy Electrical Equipment"),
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

NSE_INDEX_CSVS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
]


def fetch_index_industries() -> dict[str, str]:
    found: dict[str, str] = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    for url in NSE_INDEX_CSVS:
        try:
            r = requests.get(url, headers=headers, timeout=15)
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


def resolve_classification(sym: str, current_row: dict[str, str], index_ind: dict[str, str]) -> tuple[str, str, str, str]:
    if sym in SYMBOL_OVERRIDES:
        return SYMBOL_OVERRIDES[sym]

    seed = (
        index_ind.get(sym)
        or (current_row.get("Industry") or "").strip()
        or (current_row.get("Sector") or "").strip()
        or (current_row.get("Macro") or "").strip()
    )

    if seed in BROAD_BUCKET_MAP:
        return BROAD_BUCKET_MAP[seed]

    # If NSE index CSV gave a more specific industry string than the broad sector label,
    # keep the broad sector/macro and use the specific industry for Industry & Basic Industry.
    macro = (current_row.get("Macro") or "").strip()
    sector = (current_row.get("Sector") or "").strip()
    industry = seed or "Diversified"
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
        fieldnames = reader.fieldnames or ["Symbol", "Macro", "Sector", "Industry", "Basic Industry"]
        rows = list(reader)

    index_ind = fetch_index_industries()
    updated = 0

    for row in rows:
        sym = (row.get("Symbol") or "").strip().upper()
        if not sym:
            continue

        macro, sector, industry, basic_industry = resolve_classification(sym, row, index_ind)
        new_vals = {
            "Macro": macro,
            "Sector": sector,
            "Industry": industry,
            "Basic Industry": basic_industry,
        }

        changed = False
        for col, val in new_vals.items():
            if col in fieldnames and row.get(col) != val:
                row[col] = val
                changed = True
        if changed:
            updated += 1

    with CLASSIFICATION_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated {updated} rows in {CLASSIFICATION_PATH}")


if __name__ == "__main__":
    main()
