import csv
import time
from pathlib import Path
from urllib.parse import quote
import requests

CLASSIFICATION_PATH = Path("data/nse_classification.csv")

NSE_INDEX_CSVS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def is_missing(val: str) -> bool:
    v = (val or "").strip()
    return v == "" or v.lower() in {"other", "unclassified", "na", "n/a", "none", "null"}


def create_nse_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.nseindia.com", timeout=10)
    except requests.RequestException:
        pass
    return session


def load_index_classifications(session: requests.Session) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}

    for url in NSE_INDEX_CSVS:
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            lines = resp.text.splitlines()
            if not lines:
                continue
            reader = csv.DictReader(lines)
            for row in reader:
                norm = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k}
                sym = norm.get("symbol", "").upper()
                if not sym:
                    continue
                industry = norm.get("industry", "")
                sector = norm.get("sector", "") or industry
                macro = norm.get("macro", "") or sector
                basic_ind = norm.get("basic industry", "") or industry

                existing = mapping.get(sym, {})
                mapping[sym] = {
                    "Macro": existing.get("Macro") or macro,
                    "Sector": existing.get("Sector") or sector,
                    "Industry": existing.get("Industry") or industry,
                    "Basic Industry": existing.get("Basic Industry") or basic_ind,
                }
        except Exception as exc:
            print(f"[warn] Could not fetch {url}: {exc}")

    return mapping


def fetch_meta_info(session: requests.Session, symbol: str) -> dict[str, str]:
    api_headers = {
        **HEADERS,
        "Accept": "application/json, text/plain, */*",
        "Referer": f"https://www.nseindia.com/get-quotes/equity?symbol={quote(symbol)}",
        "X-Requested-With": "XMLHttpRequest",
    }
    url = f"https://www.nseindia.com/api/equity-meta-info?symbol={quote(symbol)}"
    try:
        resp = session.get(url, headers=api_headers, timeout=10)
        if resp.status_code != 200:
            return {}
        data = resp.json()
        industry_info = data.get("industryInfo") or {}
        if not isinstance(industry_info, dict):
            return {}
        return {
            "Macro": (industry_info.get("macro") or "").strip(),
            "Sector": (industry_info.get("sector") or "").strip(),
            "Industry": (industry_info.get("industry") or "").strip(),
            "Basic Industry": (industry_info.get("basicIndustry") or "").strip(),
        }
    except Exception:
        return {}


def main() -> None:
    if not CLASSIFICATION_PATH.exists():
        raise FileNotFoundError(f"Missing {CLASSIFICATION_PATH}")

    with CLASSIFICATION_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["Symbol", "Macro", "Sector", "Industry", "Basic Industry"]
        rows = list(reader)

    session = create_nse_session()
    index_map = load_index_classifications(session)

    updated_count = 0
    for row in rows:
        sym = (row.get("Symbol") or "").strip().upper()
        if not sym:
            continue

        candidate = index_map.get(sym, {})
        needs_lookup = any(
            is_missing(row.get(col, "")) and is_missing(candidate.get(col, ""))
            for col in ("Macro", "Sector", "Industry", "Basic Industry")
        )
        if needs_lookup:
            api_info = fetch_meta_info(session, sym)
            for k, v in api_info.items():
                if v and not candidate.get(k):
                    candidate[k] = v
            time.sleep(0.15)

        changed = False
        for col in ("Macro", "Sector", "Industry", "Basic Industry"):
            if col in fieldnames and is_missing(row.get(col, "")) and candidate.get(col):
                row[col] = candidate[col]
                changed = True

        if changed:
            updated_count += 1

    with CLASSIFICATION_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated {updated_count} rows in {CLASSIFICATION_PATH}")


if __name__ == "__main__":
    main()
