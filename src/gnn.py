# src/gnn.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATConv


def load_graph_data(
    adjacency_matrix_path: str,
    node_features_path: str,
    scale_features: bool = True,
) -> Data:
    """
    Load adjacency matrix + node features, then create a PyTorch Geometric Data object.

    edge_index is built from non-zero adjacency entries.
    Node features are optionally standardized (as in the notebook).
    """
    adjacency_matrix = pd.read_csv(adjacency_matrix_path, index_col=0).values
    edge_index = torch.tensor(np.array(np.nonzero(adjacency_matrix)), dtype=torch.long)

    node_features = pd.read_csv(node_features_path, index_col=0)

    x_np = node_features.values
    if scale_features:
        scaler = StandardScaler()
        x_np = scaler.fit_transform(x_np)

    x = torch.tensor(x_np, dtype=torch.float)
    return Data(x=x, edge_index=edge_index)


class EnhancedGNNModel(torch.nn.Module):
    """
    Attention-based GNN using GATConv layers.
    In the notebook this is used as a simple autoencoder-style objective
    (reconstruction of node features).
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=4, concat=True)
        self.conv2 = GATConv(hidden_dim * 4, output_dim, heads=1, concat=True)
        self.dropout = torch.nn.Dropout(p=dropout_rate)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index = data.x, data.edge_index
        x = F.elu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


def train_gnn(
    graph_data: Data,
    hidden_dim: int = 64,
    epochs: int = 200,
    lr: float = 0.005,
    patience: int = 15,
    seed: int = 42,
    device: Optional[str] = None,
) -> EnhancedGNNModel:
    """
    Train the GAT model with an MSE reconstruction objective:
      minimize MSE( out[node], x[node] ) on train nodes; early stop on val nodes.

    Returns the trained model.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    graph_data = graph_data.to(device)
    input_dim = graph_data.x.shape[1]
    model = EnhancedGNNModel(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=input_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    # Train/val split over nodes
    num_nodes = graph_data.x.shape[0]
    train_idx, val_idx = train_test_split(np.arange(num_nodes), test_size=0.2, random_state=seed)

    train_idx = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_idx, dtype=torch.long, device=device)

    best_val = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(graph_data)
        loss = F.mse_loss(out[train_idx], graph_data.x[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(graph_data)
            val_loss = F.mse_loss(val_out[val_idx], graph_data.x[val_idx])

        print(
            f"[gnn] epoch {epoch + 1:03d}/{epochs} | "
            f"train_mse={loss.item():.6f} | val_mse={val_loss.item():.6f}"
        )

        if val_loss.item() < best_val:
            best_val = val_loss.item()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("[gnn] Early stopping triggered.")
                break

    return model
