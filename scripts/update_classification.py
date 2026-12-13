import csv
import time
from pathlib import Path
from urllib.parse import quote
import requests

CLASSIFICATION_PATH = Path("data/nse_classification.csv")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
}


def create_nse_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get(
            "https://www.nseindia.com",
            headers={
                **HEADERS,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=10,
        )
    except requests.RequestException:
        pass
    return session


def fetch_meta_info(session: requests.Session, symbol: str) -> dict[str, str]:
    url = f"https://www.nseindia.com/api/equity-meta-info?symbol={quote(symbol)}"
    api_headers = {
        **HEADERS,
        "Referer": f"https://www.nseindia.com/get-quotes/equity?symbol={quote(symbol)}",
        "X-Requested-With": "XMLHttpRequest",
    }
    for attempt in range(2):
        try:
            resp = session.get(url, headers=api_headers, timeout=10)
            if resp.status_code in (401, 403):
                session.get("https://www.nseindia.com", timeout=10)
                continue
            if resp.status_code != 200:
                return {}
            data = resp.json()
            info = data.get("industryInfo") or {}
            if not isinstance(info, dict):
                return {}
            return {
                "Macro": (info.get("macro") or "").strip(),
                "Sector": (info.get("sector") or "").strip(),
                "Industry": (info.get("industry") or "").strip(),
                "Basic Industry": (info.get("basicIndustry") or "").strip(),
            }
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return {}


def main() -> None:
    if not CLASSIFICATION_PATH.exists():
        raise FileNotFoundError(f"Missing {CLASSIFICATION_PATH}")

    with CLASSIFICATION_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["Symbol", "Macro", "Sector", "Industry", "Basic Industry"]
        rows = list(reader)

    session = create_nse_session()
    updated = 0

    for idx, row in enumerate(rows, start=1):
        sym = (row.get("Symbol") or "").strip().upper()
        if not sym:
            continue

        vals = [(row.get(c) or "").strip() for c in ("Macro", "Sector", "Industry", "Basic Industry")]
        all_same_or_missing = (len(set(vals)) <= 1) or any(
            v == "" or v.lower() in {"other", "unclassified"} for v in vals
        )

        if all_same_or_missing:
            info = fetch_meta_info(session, sym)
            changed = False
            for col in ("Macro", "Sector", "Industry", "Basic Industry"):
                if col in fieldnames and info.get(col) and row.get(col) != info[col]:
                    row[col] = info[col]
                    changed = True
            if changed:
                updated += 1
            time.sleep(0.2)

        if idx % 25 == 0:
            print(f"Processed {idx}/{len(rows)} symbols (updated {updated})...")

    with CLASSIFICATION_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Done. Updated {updated} rows in {CLASSIFICATION_PATH}")


if __name__ == "__main__":
    main()
