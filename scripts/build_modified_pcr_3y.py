from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import pandas as pd


def compute_band_pcr(
    chain_df: pd.DataFrame,
    spot_close: float,
    dte: int,
    trade_date: str,
    symbol: str,
) -> dict:
    """
    Compute full-chain and +/-5% / +/-10% spot-band PCR from a single symbol's
    active near-month option chain rows for a given trading date.

    Expected columns in chain_df:
      - strike (float): Option strike price (unadjusted INR on trade_date)
      - call_oi (float): Call open interest
      - put_oi (float): Put open interest
    """
    if spot_close is None or spot_close <= 0 or chain_df.empty:
        return {
            "Date": trade_date,
            "Symbol": symbol,
            "Spot": float(spot_close) if spot_close else np.nan,
            "DTE": int(dte) if dte is not None else np.nan,
            "PCR_All": np.nan,
            "PCR_5pct": np.nan,
            "PCR_10pct": np.nan,
            "Band_OI_10pct": 0.0,
        }

    strikes = pd.to_numeric(chain_df["strike"], errors="coerce")
    call_oi = pd.to_numeric(chain_df["call_oi"], errors="coerce").fillna(0.0)
    put_oi = pd.to_numeric(chain_df["put_oi"], errors="coerce").fillna(0.0)

    valid = strikes.notna()
    strikes = strikes[valid]
    call_oi = call_oi[valid]
    put_oi = put_oi[valid]

    def _ratio(mask: pd.Series) -> tuple[float, float, float]:
        c_sum = float(call_oi[mask].sum())
        p_sum = float(put_oi[mask].sum())
        pcr = round(p_sum / c_sum, 4) if c_sum > 0 else np.nan
        return pcr, c_sum, p_sum

    all_mask = pd.Series(True, index=strikes.index)
    m5_mask = (strikes >= spot_close * 0.95) & (strikes <= spot_close * 1.05)
    m10_mask = (strikes >= spot_close * 0.90) & (strikes <= spot_close * 1.10)

    pcr_all, _, _ = _ratio(all_mask)
    pcr_5, _, _ = _ratio(m5_mask)
    pcr_10, c10, p10 = _ratio(m10_mask)

    return {
        "Date": str(trade_date),
        "Symbol": str(symbol).strip().upper(),
        "Spot": round(float(spot_close), 2),
        "DTE": int(dte) if dte is not None else np.nan,
        "PCR_All": pcr_all,
        "PCR_5pct": pcr_5,
        "PCR_10pct": pcr_10,
        "Band_OI_10pct": round(c10 + p10, 0),
    }


def filter_three_year_fno_universe(
    history_df: pd.DataFrame,
    lookback_days: int = 750,
    min_active_days: int = 700,
    explicit_symbols: Optional[Iterable[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Filter historical F&O records to stocks with at least `min_active_days`
    across the most recent `lookback_days` (~3 years of NSE trading days).
    """
    if history_df.empty:
        return history_df.copy(), []

    df = history_df.copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.upper()
    df["Date_dt"] = pd.to_datetime(df["Date"].astype(str), format="mixed", errors="coerce")
    df = df.dropna(subset=["Date_dt"]).sort_values(["Date_dt", "Symbol"])

    unique_dates = sorted(df["Date_dt"].unique())
    window_dates = set(unique_dates[-lookback_days:])
    win_df = df[df["Date_dt"].isin(window_dates)]

    day_counts = win_df.groupby("Symbol")["Date_dt"].nunique()
    eligible = sorted(day_counts[day_counts >= min_active_days].index.tolist())

    if explicit_symbols is not None:
        allow_set = {str(s).strip().upper() for s in explicit_symbols}
        eligible = [s for s in eligible if s in allow_set]

    filtered = win_df[win_df["Symbol"].isin(eligible)].drop(columns=["Date_dt"]).reset_index(drop=True)
    return filtered, eligible


def upsert_and_export_3y_history(
    new_daily_rows: pd.DataFrame,
    data_dir: str | Path = "data",
    lookback_days: int = 750,
    min_active_days: int = 700,
    rolling_sheet_days: int = 60,
) -> dict[str, Path]:
    """
    Append/upsert today's EOD Modified PCR rows into `data/fno_history_3y.csv`,
    enforce the 3-year continuity filter (>= 700 days in last ~750 trading days),
    and write `data/fno_history_60d_pcr.csv` and `data/latest_modified_pcr.csv`.
    """
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full_3y_path = out_dir / "fno_history_3y.csv"
    roll_60d_path = out_dir / "fno_history_60d_pcr.csv"
    latest_path = out_dir / "latest_modified_pcr.csv"

    cols = ["Date", "Symbol", "Spot", "DTE", "PCR_All", "PCR_5pct", "PCR_10pct", "Band_OI_10pct"]
    incoming = new_daily_rows[cols].copy()
    incoming["Date"] = incoming["Date"].astype(str).str.strip()
    incoming["Symbol"] = incoming["Symbol"].astype(str).str.strip().str.upper()

    if full_3y_path.exists():
        existing = pd.read_csv(full_3y_path, dtype={"Date": str, "Symbol": str})
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming

    combined = combined.drop_duplicates(subset=["Date", "Symbol"], keep="last")
    filtered_3y, eligible_syms = filter_three_year_fno_universe(
        combined,
        lookback_days=lookback_days,
        min_active_days=min_active_days,
    )

    filtered_3y.to_csv(full_3y_path, index=False)

    # 60-trading-day slice for fast Google Sheet / terminal chart loading
    filtered_3y["_dt"] = pd.to_datetime(filtered_3y["Date"], format="mixed", errors="coerce")
    recent_dates = sorted(filtered_3y["_dt"].dropna().unique())[-rolling_sheet_days:]
    roll_60d = filtered_3y[filtered_3y["_dt"].isin(recent_dates)].drop(columns=["_dt"]).reset_index(drop=True)
    roll_60d.to_csv(roll_60d_path, index=False)

    latest_date = max(recent_dates) if recent_dates else None
    latest_df = (
        filtered_3y[filtered_3y["_dt"] == latest_date].drop(columns=["_dt"]).sort_values("Symbol").reset_index(drop=True)
        if latest_date is not None
        else pd.DataFrame(columns=cols)
    )
    latest_df.to_csv(latest_path, index=False)

    return {
        "history_3y": full_3y_path,
        "history_60d": roll_60d_path,
        "latest": latest_path,
        "eligible_count": len(eligible_syms),  # type: ignore[dict-item]
    }
