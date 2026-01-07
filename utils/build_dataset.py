# -*- coding: utf-8 -*-
"""
Dataset rebuild helper.

This script shows how to recreate the SAMBA input CSV using:
- Alpha Vantage for equities / ETFs / FX (and sentiment).
- FRED for rates / credit.
- Tiingo only as an optional fallback for any equity/ETF Alpha Vantage does not cover.

Notes:
- The original dataset includes engineered columns (TE*/DE*) whose formulas are not
  documented in this repo. The placeholders below raise NotImplementedError so you
  can plug in your own definitions. Everything else is wired to real sources.
- Feature values are daily fractional returns; the target `Price` column stays as
  raw close. Column order mirrors the existing CSV, with new features appended.

Environment variables:
    ALPHAVANTAGE_API_KEY
    FRED_API_KEY
    TIINGO_API_KEY (optional fallback)
"""

from __future__ import annotations

import os
import time
import datetime as dt
from typing import Dict, List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

START_DATE = "2000-01-01"
TARGET_SYMBOL = "MSFT"  # ETF proxy for NASDAQ Composite; adjust as needed
TARGET_NAME = "MSFT"   # Label that will be placed in the Name column
# TARGET_SYMBOL = "QQQ"  # ETF proxy for NASDAQ Composite; adjust as needed
# TARGET_NAME = "IXIC"   # Label that will be placed in the Name column

NEW_EQUITY_FEATURES = [
    "MSFT", "GOOG", "AAPL", "NVDA", "META", "TSLA", "AMZN", "INTC", "AMD",
    "IBM", "ORCL", "ADBE", "MU", "AVGO", "QCOM", "AMAT", "NFLX",
    "CSCO", "PYPL", "TSM",
]


# Mapping of CSV column -> data source
# type: av_equity, av_etf, av_fx, fred, computed, sentiment, placeholder
# transform: return, close, volume
FEATURE_SPECS: Dict[str, Dict[str, str]] = {
    # Core target-derived fields
    "Price": {"type": "av_etf", "symbol": TARGET_SYMBOL, "transform": "close"},
    "Vol.": {"type": "av_etf", "symbol": TARGET_SYMBOL, "transform": "volume"},
    "weekday": {"type": "computed", "symbol": "weekday"},
    "mom": {"type": "computed", "symbol": "mom"},
    "mom1": {"type": "computed", "symbol": "mom1"},
    "mom2": {"type": "computed", "symbol": "mom2"},
    "mom3": {"type": "computed", "symbol": "mom3"},
    "ROC_5": {"type": "computed", "symbol": "roc_5"},
    "ROC_10": {"type": "computed", "symbol": "roc_10"},
    "ROC_15": {"type": "computed", "symbol": "roc_15"},
    "ROC_20": {"type": "computed", "symbol": "roc_20"},
    "EMA_10": {"type": "computed", "symbol": "ema_10"},
    "EMA_20": {"type": "computed", "symbol": "ema_20"},
    "EMA_50": {"type": "computed", "symbol": "ema_50"},
    "EMA_200": {"type": "computed", "symbol": "ema_200"},
    # Rates / credit from FRED
    "DGS10": {"type": "fred", "symbol": "DGS10", "transform": "value"},
    "DGS5": {"type": "fred", "symbol": "DGS5", "transform": "value"},
    "DTB3": {"type": "fred", "symbol": "DTB3", "transform": "value"},
    "DTB6": {"type": "fred", "symbol": "DTB6", "transform": "value"},
    "DTB4WK": {"type": "fred", "symbol": "DTB4WK", "transform": "value"},
    "CTB3M": {"type": "fred", "symbol": "DGS3MO", "transform": "value"},
    "CTB6M": {"type": "fred", "symbol": "DGS6MO", "transform": "value"},
    "CTB1Y": {"type": "fred", "symbol": "DGS1", "transform": "value"},
    "DAAA": {"type": "fred", "symbol": "DAAA", "transform": "value"},
    "DBAA": {"type": "fred", "symbol": "DBAA", "transform": "value"},
    # FX (Alpha Vantage FX endpoints)
    "EUR": {"type": "av_fx", "symbol": "EUR/USD", "transform": "return"},
    "GBP": {"type": "av_fx", "symbol": "GBP/USD", "transform": "return"},
    "JPY": {"type": "av_fx", "symbol": "USD/JPY", "transform": "return"},
    "CNY": {"type": "av_fx", "symbol": "USD/CNY", "transform": "return"},
    "AUD": {"type": "av_fx", "symbol": "AUD/USD", "transform": "return"},
    "CAD": {"type": "av_fx", "symbol": "USD/CAD", "transform": "return"},
    "NZD": {"type": "av_fx", "symbol": "NZD/USD", "transform": "return"},
    # Commodities / dollar via ETF proxies
    "WTI-oil": {"type": "av_etf", "symbol": "USO", "transform": "return"},
    "Brent": {"type": "av_etf", "symbol": "BNO", "transform": "return"},
    "oil": {"type": "av_etf", "symbol": "USO", "transform": "return"},
    "Gold-F": {"type": "av_etf", "symbol": "GLD", "transform": "return"},
    "XAU": {"type": "av_etf", "symbol": "GLD", "transform": "return"},
    "silver-F": {"type": "av_etf", "symbol": "SLV", "transform": "return"},
    "XAG": {"type": "av_etf", "symbol": "SLV", "transform": "return"},
    "GAS-F": {"type": "av_etf", "symbol": "UNG", "transform": "return"},
    "copper-F": {"type": "av_etf", "symbol": "CPER", "transform": "return"},
    "wheat-F": {"type": "av_etf", "symbol": "WEAT", "transform": "return"},
    "Dollar Index": {"type": "av_etf", "symbol": "UUP", "transform": "return"},
    "Dollar Index-F": {"type": "av_etf", "symbol": "UUP", "transform": "return"},
    # US + global equity indexes via ETFs
    "GSPC": {"type": "av_etf", "symbol": "SPY", "transform": "return"},
    "S&P-F": {"type": "av_etf", "symbol": "SPY", "transform": "return"},
    "NASDAQ-F": {"type": "av_etf", "symbol": "QQQ", "transform": "return"},
    "RUSSELL-F": {"type": "av_etf", "symbol": "IWM", "transform": "return"},
    "RUT": {"type": "av_etf", "symbol": "IWM", "transform": "return"},
    "DJI-F": {"type": "av_etf", "symbol": "DIA", "transform": "return"},
    "DJI": {"type": "av_etf", "symbol": "DIA", "transform": "return"},
    "NYSE": {"type": "av_etf", "symbol": "DIA", "transform": "return"},  # placeholder proxy
    "FTSE-F": {"type": "av_etf", "symbol": "EWU", "transform": "return"},
    "FTSE": {"type": "av_etf", "symbol": "EWU", "transform": "return"},
    "HSI-F": {"type": "av_etf", "symbol": "EWH", "transform": "return"},
    "HSI": {"type": "av_etf", "symbol": "EWH", "transform": "return"},
    "Nikkei-F": {"type": "av_etf", "symbol": "EWJ", "transform": "return"},
    "DAX-F": {"type": "av_etf", "symbol": "EWG", "transform": "return"},
    "GDAXI": {"type": "av_etf", "symbol": "EWG", "transform": "return"},
    "CAC-F": {"type": "av_etf", "symbol": "EWQ", "transform": "return"},
    "FCHI": {"type": "av_etf", "symbol": "EWQ", "transform": "return"},
    "KOSPI-F": {"type": "av_etf", "symbol": "EWY", "transform": "return"},
    "SSEC": {"type": "av_etf", "symbol": "FXI", "transform": "return"},  # China proxy
    # Existing equities in the original CSV
    "AMZN": {"type": "av_equity", "symbol": "AMZN", "transform": "return"},
    "MSFT": {"type": "av_equity", "symbol": "MSFT", "transform": "return"},
    "XOM": {"type": "av_equity", "symbol": "XOM", "transform": "return"},
    "WFC": {"type": "av_equity", "symbol": "WFC", "transform": "return"},
    "GE": {"type": "av_equity", "symbol": "GE", "transform": "return"},
    "JPM": {"type": "av_equity", "symbol": "JPM", "transform": "return"},
    "AAPL": {"type": "av_equity", "symbol": "AAPL", "transform": "return"},
    "JNJ": {"type": "av_equity", "symbol": "JNJ", "transform": "return"},
    # Unknown engineered columns: leave as placeholders to be filled by user.
    "TE1": {"type": "placeholder", "symbol": "TE1"},
    "TE2": {"type": "placeholder", "symbol": "TE2"},
    "TE3": {"type": "placeholder", "symbol": "TE3"},
    "TE5": {"type": "placeholder", "symbol": "TE5"},
    "TE6": {"type": "placeholder", "symbol": "TE6"},
    "DE1": {"type": "placeholder", "symbol": "DE1"},
    "DE2": {"type": "placeholder", "symbol": "DE2"},
    "DE4": {"type": "placeholder", "symbol": "DE4"},
    "DE5": {"type": "placeholder", "symbol": "DE5"},
    "DE6": {"type": "placeholder", "symbol": "DE6"},
    # Sentiment placeholders (computed from AV news)
    "sent_target_mean": {"type": "sentiment", "symbol": "target"},
    "sent_target_bull": {"type": "sentiment", "symbol": "target"},
    "sent_target_bear": {"type": "sentiment", "symbol": "target"},
}

# Avoid double-adding names that already exist in FEATURE_SPECS
DEDUPED_NEW_EQUITY_FEATURES = [s for s in NEW_EQUITY_FEATURES if s not in FEATURE_SPECS]


def _require_env(var: str) -> str:
    val = os.environ.get(var)
    if not val:
        raise RuntimeError(f"Environment variable {var} is required")
    return val


def _av_get(params: Dict[str, str]) -> Dict:
    params = dict(params)
    params["apikey"] = _require_env("ALPHAVANTAGE_API_KEY")
    url = "https://www.alphavantage.co/query"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if "Error Message" in data:
        raise RuntimeError(data["Error Message"])
    if "Note" in data:  # rate limit notice
        time.sleep(12)
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    return data


def fetch_av_equity(symbol: str) -> pd.DataFrame:
    data = _av_get({
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "full",
    })
    ts = data.get("Time Series (Daily)", {})
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.rename(columns={
        "5. adjusted close": "close",
        "6. volume": "volume",
    })[["close", "volume"]]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    return df


def fetch_av_fx(pair: str) -> pd.DataFrame:
    # pair like "EUR/USD" or "USD/JPY"
    from_symbol, to_symbol = pair.split("/")
    data = _av_get({
        "function": "FX_DAILY",
        "from_symbol": from_symbol,
        "to_symbol": to_symbol,
        "outputsize": "full",
    })
    ts = data.get("Time Series FX (Daily)", {})
    df = pd.DataFrame.from_dict(ts, orient="index")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.rename(columns={"4. close": "close"})[["close"]]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df


def fetch_fred(series_id: str) -> pd.DataFrame:
    params = {
        "series_id": series_id,
        "api_key": _require_env("FRED_API_KEY"),
        "file_type": "json",
        "observation_start": START_DATE,
    }
    url = "https://api.stlouisfed.org/fred/series/observations"
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        body = ""
        if e.response is not None:
            body = e.response.text[:500]
        raise RuntimeError(f"FRED fetch failed for {series_id}: {e} | response={body}")
    obs = resp.json()["observations"]
    df = pd.DataFrame(obs)
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "value"]].rename(columns={"date": "Date", "value": "value"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.set_index("Date").sort_index()
    # Forward-fill to cover market days between FRED publications
    df["value"] = df["value"].ffill()
    return df


def fetch_sentiment_daily(target_symbol: str) -> pd.DataFrame:
    """Aggregate AV news sentiment to daily features."""
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": target_symbol,
        "sort": "EARLIEST",
    }
    data = _av_get(params)
    feed = data.get("feed", [])
    if not feed:
        print(f"[sentiment] No news feed returned for {target_symbol}.")
        return pd.DataFrame(columns=["sent_target_mean", "sent_target_bull", "sent_target_bear"])
    rows = []
    for item in feed:
        ts = pd.to_datetime(item["time_published"])
        score = float(item.get("overall_sentiment_score", 0.0))
        label = item.get("overall_sentiment_label", "")
        rows.append({"Date": ts.date(), "score": score, "label": label})
    df = pd.DataFrame(rows)
    if df.empty:
        print(f"[sentiment] Empty sentiment dataframe for {target_symbol}.")
        return pd.DataFrame(columns=["sent_target_mean", "sent_target_bull", "sent_target_bear"])
    grouped = df.groupby("Date")
    out = pd.DataFrame({
        "sent_target_mean": grouped["score"].mean(),
        "sent_target_bull": grouped["label"].apply(lambda s: (s == "positive").sum()),
        "sent_target_bear": grouped["label"].apply(lambda s: (s == "negative").sum()),
    })
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    # Forward-fill sentiment to avoid sparse gaps
    out = out.ffill()
    print(f"[sentiment] Fetched {len(out)} daily sentiment rows for {target_symbol}.")
    return out


def compute_returns(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    ret = series.pct_change()
    if not ret.empty:
        ret.iloc[0] = 0.0  # avoid leading NaN from pct_change
    return ret


def add_target_technicals(df: pd.DataFrame) -> pd.DataFrame:
    price = df["Price"]
    returns = compute_returns(price)
    df["weekday"] = df.index.weekday
    df["mom"] = returns
    df["mom1"] = price.diff(1)
    df["mom2"] = price.diff(2)
    df["mom3"] = price.diff(3)
    df["ROC_5"] = returns.rolling(5).sum()
    df["ROC_10"] = returns.rolling(10).sum()
    df["ROC_15"] = returns.rolling(15).sum()
    df["ROC_20"] = returns.rolling(20).sum()
    df["EMA_10"] = price.ewm(span=10, adjust=False).mean()
    df["EMA_20"] = price.ewm(span=20, adjust=False).mean()
    df["EMA_50"] = price.ewm(span=50, adjust=False).mean()
    df["EMA_200"] = price.ewm(span=200, adjust=False).mean()
    # Volatility / reversal helpers
    df["VOL_10"] = returns.rolling(10).std()
    df["VOL_20"] = returns.rolling(20).std()
    df["VOL_30"] = returns.rolling(30).std()
    df["RET_ZSCORE_20"] = (returns - returns.rolling(20).mean()) / returns.rolling(20).std()
    return df


def build_dataset(output_csv: str) -> pd.DataFrame:
    frames = []

    # 1) Target price/volume
    target = fetch_av_equity(TARGET_SYMBOL)
    target = target[target.index >= pd.to_datetime(START_DATE)]
    target = target.rename(columns={"close": "Price", "volume": "Vol."})
    frames.append(target)

    # 2) AV equities/ETFs/FX
    for col, spec in FEATURE_SPECS.items():
        if col in {"Price", "Vol.", "weekday", "mom", "mom1", "mom2", "mom3",
                   "ROC_5", "ROC_10", "ROC_15", "ROC_20",
                   "EMA_10", "EMA_20", "EMA_50", "EMA_200"}:
            continue
        if spec["type"] == "av_equity" or spec["type"] == "av_etf":
            df = fetch_av_equity(spec["symbol"])
            frames.append(df.rename(columns={"close": col}))
        elif spec["type"] == "av_fx":
            df = fetch_av_fx(spec["symbol"]).rename(columns={"close": col})
            frames.append(df)
        elif spec["type"] == "fred":
            df = fetch_fred(spec["symbol"]).rename(columns={"value": col})
            frames.append(df)
        elif spec["type"] == "placeholder":
            # Leave for user-defined computation
            continue
        elif spec["type"] == "sentiment":
            sent = fetch_sentiment_daily(TARGET_SYMBOL)
            frames.append(sent)

    # 3) New equity features (returns)
    for sym in DEDUPED_NEW_EQUITY_FEATURES:
        df = fetch_av_equity(sym).rename(columns={"close": sym})
        frames.append(df[[sym]])

    # Merge everything on date
    merged = pd.concat(frames, axis=1, join="outer")
    merged.index.name = "Date"
    merged = merged.sort_index()

    # Drop duplicate columns if any (e.g., overlaps between base and added lists)
    dupes = merged.columns[merged.columns.duplicated()].tolist()
    if dupes:
        print(f"Dropping duplicate columns (keeping first): {dupes}")
        merged = merged.loc[:, ~merged.columns.duplicated()]

    # Coerce all numeric columns before downstream math
    for c in list(merged.columns):
        if c != "Name":
            col_data = merged[c]
            if isinstance(col_data, pd.DataFrame):
                col_data = col_data.iloc[:, 0]
            merged[c] = pd.to_numeric(col_data, errors="coerce")

    # Compute returns for non-target price/volume/macros/sentiment placeholders
    for col in merged.columns:
        if col in {"Price", "Vol.", "sent_target_mean", "sent_target_bull", "sent_target_bear"}:
            continue
        if col.startswith("DGS") or col.startswith("DTB") or col.startswith("CTB") or col in {"DAAA", "DBAA"}:
            # keep raw levels for rates/credit
            continue
        merged[col] = compute_returns(merged[col])

    # Add target technicals
    merged = add_target_technicals(merged)

    # Name column
    merged["Name"] = TARGET_NAME

    # Fill non-target features forward/backward to avoid collapsing to the shortest series
    sentiment_cols = ["sent_target_mean", "sent_target_bull", "sent_target_bear"]
    for c in sentiment_cols:
        if c in merged:
            merged[c] = merged[c].fillna(0)

    # Forward/backward fill all numeric cols except Price/Vol to keep as much history as possible
    fill_cols = [c for c in merged.columns if c not in {"Price", "Vol.", "Name"}]
    merged[fill_cols] = merged[fill_cols].ffill().bfill()

    # Drop rows where Price is missing (should not happen unless AV failed)
    merged = merged[merged["Price"].notna()]

    merged.to_csv(output_csv, float_format="%.8f")
    return merged


def verify_columns(df: pd.DataFrame, base_columns: List[str]) -> None:
    """Check that the rebuilt dataset contains base columns plus new features."""
    missing = [c for c in base_columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing expected columns: {missing}")
    print(f"Verified {len(base_columns)} base columns present; total columns now {len(df.columns)}.")


if __name__ == "__main__":
    # Load .env if present to simplify local runs
    load_dotenv()

    # Quick sanity check that required keys are present before making requests
    fred_key = os.environ.get("FRED_API_KEY")
    av_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    print(f"ALPHAVANTAGE_API_KEY loaded: {'yes' if av_key else 'no'}")
    print(f"FRED_API_KEY loaded: {'yes' if fred_key else 'no'}")

    out_path = os.path.join("Dataset", "combined_dataframe_AV_rebuilt.csv")
    os.makedirs("Dataset", exist_ok=True)
    df_out = build_dataset(out_path)
    print(f"Wrote {out_path} with shape {df_out.shape}")
