# scripts/run_pipeline.py

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import argparse
import os
from typing import List, Optional, Dict

import pandas as pd

from src.download import download_historical_data, get_default_tickers_us_sp500_top
from src.clean import process_all_files
from src.networks import (
    load_cleaned_data,
    split_data_by_time,
    calculate_correlation,
    calculate_correlation_by_time,
    save_network,
    create_graph,
    analyze_graph,
    calculate_centrality_measures,
    save_centrality_results,
    generate_node_features,
    save_node_features,
)
from src.gnn import load_graph_data, train_gnn

import torch


def ensure_dirs(*dirs: str) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def run_pipeline(
    tickers: List[str],
    start_date: str,
    end_date: str,
    interval: str,
    corr_threshold: float,
    z_threshold: float,
    fill_method: str,
    do_yearly: bool,
    do_gnn: bool,
    hidden_dim: int,
    epochs: int,
    lr: float,
    patience: int,
    seed: int,
    device: Optional[str],
    raw_dir: str,
    cleaned_dir: str,
    network_dir: str,
    centrality_dir: str,
    results_dir: str,
) -> None:
    ensure_dirs(raw_dir, cleaned_dir, network_dir, centrality_dir, results_dir)

    # -----------------------
    # 1) Download raw data
    # -----------------------
    print("\n=== [1/6] Download data ===")
    download_historical_data(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        output_dir=raw_dir,
        interval=interval,
    )

    # -----------------------
    # 2) Clean data
    # -----------------------
    print("\n=== [2/6] Clean data ===")
    process_all_files(
        input_dir=raw_dir,
        output_dir=cleaned_dir,
        z_threshold=z_threshold,
        fill_method=fill_method,
    )

    # -----------------------
    # 3) Build networks
    # -----------------------
    print("\n=== [3/6] Build networks (full period) ===")
    data = load_cleaned_data(cleaned_dir)

    adj_full, corr_full = calculate_correlation(data, threshold=corr_threshold)
    save_network(adj_full, corr_full, output_dir=network_dir, threshold=corr_threshold, period=None)

    # Save basic graph stats (full)
    G_full = create_graph(adj_full)
    stats_full = analyze_graph(G_full)
    stats_path = os.path.join(results_dir, "graph_stats_full_period.csv")
    pd.DataFrame([stats_full]).to_csv(stats_path, index=False)
    print(f"[stats] Saved -> {stats_path}")

    # Optional: yearly networks
    if do_yearly:
        print("\n=== [3b/6] Build networks (yearly) ===")
        data_by_year = split_data_by_time(data, window_size="1YE")
        adjacency_by_year, correlation_by_year = calculate_correlation_by_time(
            data_by_year, threshold=corr_threshold
        )
        yearly_stats_rows = []
        for year, adj in adjacency_by_year.items():
            corr = correlation_by_year[year]
            save_network(adj, corr, output_dir=network_dir, threshold=corr_threshold, period=year)

            G_year = create_graph(adj)
            s = analyze_graph(G_year)
            s["Period"] = year
            yearly_stats_rows.append(s)

        yearly_stats_path = os.path.join(results_dir, "graph_stats_by_year.csv")
        pd.DataFrame(yearly_stats_rows).to_csv(yearly_stats_path, index=False)
        print(f"[stats] Saved -> {yearly_stats_path}")

    # -----------------------
    # 4) Centrality measures
    # -----------------------
    print("\n=== [4/6] Centrality metrics (full period) ===")
    centrality_full = calculate_centrality_measures(G_full)
    centrality_path = os.path.join(centrality_dir, f"centrality_metrics_full_threshold_{corr_threshold}.csv")
    save_centrality_results(centrality_full, centrality_path)

    # Optional: centrality per year
    if do_yearly:
        print("\n=== [4b/6] Centrality metrics (yearly) ===")
        # Recompute quickly from saved or in-memory yearly adjacencies
        for year, df_year in split_data_by_time(data, window_size="1YE").items():
            adj_y, _ = calculate_correlation(df_year, threshold=corr_threshold)
            G_y = create_graph(adj_y)
            cent_y = calculate_centrality_measures(G_y)
            outp = os.path.join(
                centrality_dir, f"centrality_metrics_{year}_threshold_{corr_threshold}.csv"
            )
            save_centrality_results(cent_y, outp)

    # -----------------------
    # 5) Node features
    # -----------------------
    print("\n=== [5/6] Node feature engineering ===")
    node_features = generate_node_features(cleaned_dir)
    node_features_path = os.path.join(network_dir, "node_features.csv")
    save_node_features(node_features, node_features_path)

    # -----------------------
    # 6) Train GNN (optional)
    # -----------------------
    if do_gnn:
        print("\n=== [6/6] Train GNN (GAT) ===")
        # Uses the "full period" adjacency matrix saved by save_network()
        adj_path = os.path.join(network_dir, f"adjacency_matrix_full_threshold_{corr_threshold}.csv")
        graph_data = load_graph_data(
            adjacency_matrix_path=adj_path,
            node_features_path=node_features_path,
            scale_features=True,
        )

        model = train_gnn(
            graph_data=graph_data,
            hidden_dim=hidden_dim,
            epochs=epochs,
            lr=lr,
            patience=patience,
            seed=seed,
            device=device,
        )

        model_path = os.path.join(results_dir, "trained_gnn_model.pth")
        torch.save(model.state_dict(), model_path)
        print(f"[gnn] Saved model -> {model_path}")

    print("\n✅ Pipeline completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-shot pipeline: download → clean → networks → centrality → node features → (optional) GNN."
    )

    parser.add_argument("--tickers", type=str, default="", help="Comma-separated tickers. If empty, uses defaults.")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default="2024-01-01")
    parser.add_argument("--interval", type=str, default="1d")

    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--z-threshold", type=float, default=3.0)
    parser.add_argument("--fill-method", type=str, default="linear", choices=["linear", "ffill", "bfill"])

    parser.add_argument("--yearly", action="store_true", help="Also compute yearly networks + centralities.")
    parser.add_argument("--no-gnn", action="store_true", help="Skip GNN training.")

    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="cuda/cpu. If omitted, auto-detect.")

    parser.add_argument("--raw-dir", type=str, default="historical_data")
    parser.add_argument("--cleaned-dir", type=str, default="cleaned_data")
    parser.add_argument("--network-dir", type=str, default="network_data")
    parser.add_argument("--centrality-dir", type=str, default="centrality_data")
    parser.add_argument("--results-dir", type=str, default="results")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.tickers.strip():
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = get_default_tickers_us_sp500_top()

    run_pipeline(
        tickers=tickers,
        start_date=args.start,
        end_date=args.end,
        interval=args.interval,
        corr_threshold=args.corr_threshold,
        z_threshold=args.z_threshold,
        fill_method=args.fill_method,
        do_yearly=args.yearly,
        do_gnn=(not args.no_gnn),
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        raw_dir=args.raw_dir,
        cleaned_dir=args.cleaned_dir,
        network_dir=args.network_dir,
        centrality_dir=args.centrality_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
