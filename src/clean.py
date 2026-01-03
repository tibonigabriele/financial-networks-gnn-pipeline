# src/clean.py
from __future__ import annotations

import os
from typing import Optional

import pandas as pd

def clean_stock_data(
    file_path: str,
    output_dir: str,
    z_threshold: float = 3.0,
    fill_method: str = "linear",
) -> str:
    """
    Robust cleaning for Yahoo Finance CSVs.

    Supports both formats:
      - Date, Open, High, Low, Close, Volume (6 cols)
      - Date, Open, High, Low, Close, Adj Close, Volume (7 cols)

    Steps:
      - load CSV with headers (preferred),
      - fallback to legacy parsing if needed,
      - parse Date,
      - convert numeric columns,
      - remove outliers via Z-score,
      - impute missing values.
    """
    # ---------- 1) Preferred: read with header ----------
    try:
        data = pd.read_csv(file_path)
    except Exception:
        data = pd.read_csv(file_path, header=None)

    # If header not detected or columns look wrong, try fallback (legacy notebook style)
    # yfinance CSV usually has 'Date' column. If not, we fallback.
    if "Date" not in data.columns:
        # legacy fallback: sometimes files had extra lines; try skipping 3 rows
        data = pd.read_csv(file_path, skiprows=3, header=None)

        # Now decide 6 vs 7 columns
        if data.shape[1] == 7:
            data.columns = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        elif data.shape[1] == 6:
            data.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
        else:
            raise ValueError(
                f"Unexpected column count in {file_path}: {data.shape[1]} columns."
            )
    else:
        # Standardize column naming (yfinance uses 'Adj Close' when present)
        # Keep only relevant columns in a consistent order.
        cols = list(data.columns)

        # Some exports might have lowercase or spaces; normalize lightly
        data.columns = [c.strip() for c in data.columns]

        if "Adj Close" in data.columns:
            keep = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        else:
            keep = ["Date", "Open", "High", "Low", "Close", "Volume"]

        missing = [c for c in keep if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns in {file_path}: {missing}")

        data = data[keep].copy()

    # ---------- 2) Parse and sort Date ----------
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"]).sort_values("Date")

    # ---------- 3) Numeric conversion ----------
    numeric_columns = [c for c in data.columns if c != "Date"]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # ---------- 4) Outlier removal via Z-score ----------
    for col in numeric_columns:
        std = data[col].std(skipna=True)
        if std is None or std == 0:
            continue
        z = (data[col] - data[col].mean(skipna=True)) / std
        data = data[(z.abs() <= z_threshold) | data[col].isnull()]

    # ---------- 5) Impute missing ----------
    data = data.set_index("Date")
    if fill_method == "linear":
        data = data.interpolate(method="linear")
    elif fill_method in {"ffill", "bfill"}:
        data = data.fillna(method=fill_method)
    else:
        raise ValueError("fill_method must be one of: 'linear', 'ffill', 'bfill'")

    data = data.reset_index()

    # ---------- 6) Save ----------
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(
        output_dir,
        os.path.basename(file_path).replace(".csv", "_cleaned.csv"),
    )
    data.to_csv(out_path, index=False)
    print(f"[clean] Saved -> {out_path}")
    return out_path


def process_all_files(
    input_dir: str,
    output_dir: str,
    z_threshold: float = 3.0,
    fill_method: str = "linear",
) -> None:
    """
    Clean all CSV files in a directory.
    """
    for file_name in os.listdir(input_dir):
        if file_name.endswith(".csv"):
            file_path = os.path.join(input_dir, file_name)
            clean_stock_data(file_path, output_dir, z_threshold=z_threshold, fill_method=fill_method)