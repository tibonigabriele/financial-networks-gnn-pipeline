# src/download.py
from __future__ import annotations

import os
from typing import Iterable, List, Optional

import yfinance as yf


def download_historical_data(
    tickers: Iterable[str],
    start_date: str,
    end_date: str,
    output_dir: str,
    interval: str = "1d",
) -> List[str]:
    """
    Download historical OHLCV data from Yahoo Finance and save one CSV per ticker.

    Parameters
    ----------
    tickers : Iterable[str]
        List/iterable of tickers (e.g., ["AAPL", "MSFT"]).
    start_date : str
        Start date, format "YYYY-MM-DD".
    end_date : str
        End date, format "YYYY-MM-DD".
    output_dir : str
        Directory where CSV files will be saved.
    interval : str
        Data interval (e.g., "1d", "1h"). Default: "1d".

    Returns
    -------
    List[str]
        List of filepaths successfully written.
    """
    os.makedirs(output_dir, exist_ok=True)

    written: List[str] = []
    for ticker in tickers:
        print(f"[download] {ticker} ...")
        try:
            data = yf.download(ticker, start=start_date, end=end_date, interval=interval)
            if data is None or data.empty:
                print(f"[download] No data for {ticker}. Skipping.")
                continue

            out_path = os.path.join(output_dir, f"{ticker}.csv")
            data.to_csv(out_path)
            written.append(out_path)
            print(f"[download] Saved -> {out_path}")
        except Exception as e:
            print(f"[download] Error for {ticker}: {e}")

    return written


def get_default_tickers_us_sp500_top() -> List[str]:
    """
    Default ticker set (as in the notebook's idea of using large US companies).
    Keep it small/curated for reproducibility; extend as needed.
    """
    return [
        "AAPL", "MSFT", "NVDA", "GOOG", "GOOGL", "AMZN", "META", "TSLA",
        "BRK-B", "JPM", "V", "UNH", "XOM", "PG", "MA"
    ]
