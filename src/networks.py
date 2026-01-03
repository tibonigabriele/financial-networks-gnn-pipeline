# src/networks.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import networkx as nx


def load_cleaned_data(cleaned_dir: str) -> pd.DataFrame:
    """
    Load all *_cleaned.csv files and return a wide DataFrame:
      index = Date
      columns = tickers
      values = Close

    This matches the notebook's correlation-based network construction.
    """
    close_frames = []

    for file_name in os.listdir(cleaned_dir):
        if not file_name.endswith("_cleaned.csv"):
            continue

        ticker = file_name.replace("_cleaned.csv", "")
        fp = os.path.join(cleaned_dir, file_name)

        df = pd.read_csv(fp)
        if "Date" not in df.columns or "Close" not in df.columns:
            raise ValueError(f"Missing Date/Close in {fp}")

        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date")
        df = df[["Date", "Close"]].rename(columns={"Close": ticker}).set_index("Date")

        close_frames.append(df)

    if not close_frames:
        raise FileNotFoundError(f"No cleaned files found in: {cleaned_dir}")

    data = pd.concat(close_frames, axis=1).sort_index()
    return data


def split_data_by_time(data: pd.DataFrame, window_size: str = "1YE") -> Dict[str, pd.DataFrame]:
    """
    Split a Date-indexed DataFrame into time windows.

    Notes
    -----
    The notebook used window_size='1YE'. In pandas, resampling/period slicing can be
    expressed in different ways; here we implement a robust grouping by year boundaries.

    Returns a dict:
      { "YYYY": df_year, ... }
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("data must have a DatetimeIndex")

    # Simple and robust: group by calendar year
    out: Dict[str, pd.DataFrame] = {}
    for year, df_year in data.groupby(data.index.year):
        out[str(year)] = df_year
    return out


def calculate_correlation(
    data: pd.DataFrame,
    threshold: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute correlation matrix and a binary adjacency matrix via thresholding.

    adjacency[i,j] = 1 if corr(i,j) >= threshold else 0
    Diagonal is forced to 0 (no self-loops).
    """
    corr = data.corr()
    adj = (corr >= threshold).astype(int)
    np.fill_diagonal(adj.values, 0)
    return adj, corr


def calculate_correlation_by_time(
    data_by_time: Dict[str, pd.DataFrame],
    threshold: float,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    For each period (e.g., each year), compute adjacency+correlation matrices.
    """
    adjacency_matrices: Dict[str, pd.DataFrame] = {}
    correlation_matrices: Dict[str, pd.DataFrame] = {}

    for period, df in data_by_time.items():
        adj, corr = calculate_correlation(df, threshold=threshold)
        adjacency_matrices[period] = adj
        correlation_matrices[period] = corr

    return adjacency_matrices, correlation_matrices


def save_network(
    adjacency_matrix: pd.DataFrame,
    correlation_matrix: pd.DataFrame,
    output_dir: str,
    threshold: float,
    period: Optional[str] = None,
) -> None:
    """
    Save adjacency and correlation matrices as CSV.
    File naming matches the notebook pattern.
    """
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{period}_threshold_{threshold}" if period else f"_full_threshold_{threshold}"
    adjacency_matrix.to_csv(os.path.join(output_dir, f"adjacency_matrix{suffix}.csv"))
    correlation_matrix.to_csv(os.path.join(output_dir, f"correlation_matrix{suffix}.csv"))
    print(f"[networks] Saved matrices -> {output_dir} (period={period}, threshold={threshold})")


# ----------------------------
# Graph construction + metrics
# ----------------------------

def create_graph(adjacency_matrix: pd.DataFrame) -> nx.Graph:
    """
    Create an undirected graph from a binary adjacency matrix.
    """
    return nx.from_pandas_adjacency(adjacency_matrix)


def analyze_graph(G: nx.Graph) -> Dict[str, float]:
    """
    Compute basic network-level metrics used in exploratory analysis.
    """
    if G.number_of_nodes() == 0:
        return {
            "Number of Nodes": 0,
            "Number of Edges": 0,
            "Density": 0.0,
            "Average Degree": 0.0,
            "Average Clustering Coefficient": 0.0,
        }

    return {
        "Number of Nodes": float(G.number_of_nodes()),
        "Number of Edges": float(G.number_of_edges()),
        "Density": float(nx.density(G)),
        "Average Degree": float(sum(dict(G.degree()).values()) / G.number_of_nodes()),
        "Average Clustering Coefficient": float(nx.average_clustering(G)),
    }


def calculate_centrality_measures(G: nx.Graph) -> pd.DataFrame:
    """
    Node-level centrality measures (as in the notebook):
      - closeness
      - betweenness
      - PageRank
    """
    closeness = nx.closeness_centrality(G)
    betweenness = nx.betweenness_centrality(G)
    pagerank = nx.pagerank(G)

    return pd.DataFrame(
        {
            "Node": list(G.nodes),
            "Closeness Centrality": [closeness[n] for n in G.nodes],
            "Betweenness Centrality": [betweenness[n] for n in G.nodes],
            "PageRank": [pagerank[n] for n in G.nodes],
        }
    )


def save_centrality_results(centrality_df: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    centrality_df.to_csv(output_path, index=False)
    print(f"[centrality] Saved -> {output_path}")


# ----------------------------
# Node features for the GNN
# ----------------------------

def generate_node_features(cleaned_data_dir: str) -> pd.DataFrame:
    """
    Build node features per ticker from cleaned OHLCV files (as in the notebook):
      - Mean_Close, Std_Close, Mean_Volume, Max_Close, Min_Close, Volatility (Std/Mean).

    Returns a DataFrame indexed by Ticker.
    """
    feature_rows = []

    for file_name in os.listdir(cleaned_data_dir):
        if not file_name.endswith("_cleaned.csv"):
            continue

        ticker = file_name.replace("_cleaned.csv", "")
        fp = os.path.join(cleaned_data_dir, file_name)
        df = pd.read_csv(fp)

        if "Close" not in df.columns or "Volume" not in df.columns:
            raise ValueError(f"Missing Close/Volume in {fp}")

        mean_close = df["Close"].mean()
        std_close = df["Close"].std()
        mean_volume = df["Volume"].mean()
        max_close = df["Close"].max()
        min_close = df["Close"].min()
        volatility = (std_close / mean_close) if mean_close != 0 else 0.0

        feature_rows.append(
            {
                "Ticker": ticker,
                "Mean_Close": mean_close,
                "Std_Close": std_close,
                "Mean_Volume": mean_volume,
                "Max_Close": max_close,
                "Min_Close": min_close,
                "Volatility": volatility,
            }
        )

    features = pd.DataFrame(feature_rows).set_index("Ticker").sort_index()
    return features


def save_node_features(features: pd.DataFrame, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    features.to_csv(output_path)
    print(f"[features] Saved -> {output_path}")