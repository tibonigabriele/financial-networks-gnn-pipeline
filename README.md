
# Financial Networks and Market Forecasting
## A Learning from Networks Approach

This repository presents a **reproducible research pipeline** for modeling financial markets through **correlation-based networks** and **Graph Neural Networks (GNNs)**.

The project explores how cross-asset dependencies can be represented as graphs and how graph-based learning can be used to extract informative representations of financial systems.

The implementation follows a fully modular and end-to-end structure:  
**data acquisition → cleaning → network construction → network analysis → node feature engineering → GNN training**.

---

## Research Motivation

Financial markets are inherently structured systems where assets are not independent but linked through complex dependency patterns (sectoral exposure, systemic risk, macroeconomic drivers).

Correlation matrices, commonly used in quantitative finance, naturally induce a **graph structure**:
- nodes represent assets,
- edges encode statistically significant co-movements.

This project leverages this perspective to:
1. construct **financial networks** from historical price data,
2. analyze their **topological and centrality properties**,
3. learn **graph-aware representations** via **Graph Attention Networks (GATs)**.

The goal is methodological and exploratory, providing a foundation for more advanced forecasting or risk-modelling tasks.

---

## Methodological Overview

### 1. Data Acquisition
- Historical OHLCV data downloaded from **Yahoo Finance**.
- One CSV file per asset.

**Module:** `src/download.py`

---

### 2. Data Cleaning
- Standardization of raw Yahoo Finance format.
- Outlier removal via Z-score filtering.
- Missing value imputation (linear interpolation or forward/backward fill).

**Module:** `src/clean.py`

---

### 3. Network Construction
- Close prices are aligned into a wide time-indexed table.
- Pearson correlation matrix is computed.
- A binary adjacency matrix is obtained by thresholding correlations.
- Self-loops are removed.

Networks can be built:
- on the **full time period**,
- or **year by year** (temporal slicing).

**Module:** `src/networks.py`

---

### 4. Network Analysis
For each constructed graph:
- **Network-level metrics**:
  - density,
  - average degree,
  - clustering coefficient.
- **Node-level metrics**:
  - closeness centrality,
  - betweenness centrality,
  - PageRank.

These metrics provide interpretable descriptors of market structure.

**Module:** `src/networks.py`

---

### 5. Node Feature Engineering
Each asset/node is described using statistics derived from its cleaned price series:
- mean and standard deviation of closing prices,
- average traded volume,
- minimum and maximum price,
- volatility proxy (std / mean).

The resulting feature matrix is used as node input to the GNN.

**Module:** `src/networks.py`

---

### 6. Graph Neural Network (GAT)
- The financial network is converted into a **PyTorch Geometric** `Data` object.
- Node features are standardized.
- A **Graph Attention Network (GAT)** is trained using an **autoencoder-style objective**:
  - the model reconstructs node features,
  - minimizing MSE between predicted and original features.
- Early stopping is applied on a validation subset of nodes.

This step demonstrates how network structure can be embedded into learned representations.

**Module:** `src/gnn.py`

---

## Repository Structure

```text
.
├─ notebooks/
│  └─ Financial_Networks_and_Market_Forecasting.ipynb
│
├─ src/
│  ├─ download.py
│  ├─ clean.py
│  ├─ networks.py
│  └─ gnn.py
│
├─ scripts/
│  └─ run_pipeline.py
│
├─ historical_data/      # raw downloaded data (optional / usually ignored)
├─ cleaned_data/         # cleaned time series (optional / usually ignored)
├─ network_data/         # adjacency & correlation matrices + node_features.csv
│  └─ samples/           # versioned mini-output for quick inspection
├─ centrality_data/      # centrality metrics
├─ results/              # graph statistics and trained models
└─ README.md

```
----------


## Environment Setup (Virtual Environment)

It is recommended to run the project inside a Python virtual environment to ensure dependency isolation and full reproducibility.

### Windows (PowerShell)

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

----------

## One-Shot Execution (Recommended)

The entire pipeline can be executed end-to-end with a **single command**.

### Default run

```bash
python scripts/run_pipeline.py

```

This performs:

1.  data download,
    
2.  data cleaning,
    
3.  full-period network construction,
    
4.  centrality analysis,
    
5.  node feature generation,
    
6.  GNN training.
    

----------

### Optional flags

**Skip GNN training**

```bash
python scripts/run_pipeline.py --no-gnn

```

**Enable yearly (time-sliced) networks**

```bash
python scripts/run_pipeline.py --yearly

```

**Custom ticker set**

```bash
python scripts/run_pipeline.py --tickers "AAPL,MSFT,NVDA,AMZN"

```

**Change correlation threshold**

```bash
python scripts/run_pipeline.py --corr-threshold 0.85

```

----------

## Outputs and Artifacts

Running the pipeline generates:

-   `network_data/`
    
    -   adjacency matrices,
        
    -   correlation matrices,
        
    -   `node_features.csv`.
        
-   `centrality_data/`
    
    -   centrality metrics per node (full period and optional yearly).
        
-   `results/`
    
    -   graph-level statistics,
        
    -   trained GNN model (`trained_gnn_model.pth`).
        

All artifacts are saved in CSV or PyTorch-native formats for downstream analysis.

----------

## Versioned Sample Outputs

For transparency and quick inspection, a small set of **sample outputs** (generated using a limited ticker set over a short time window) is included in:

```text
network_data/samples/

```

These files illustrate:

-   the structure of adjacency and correlation matrices,
    
-   node-level centrality metrics,
    
-   engineered node features,
    
-   graph-level statistics.
    

All other outputs are reproducible via the pipeline and intentionally excluded from version control.

----------

## Reproducibility Notes

-   All randomness is controlled via explicit seeds.
    
-   Data generation and processing steps are fully scripted.
    
-   Large raw datasets can be excluded from version control without breaking reproducibility.
    

----------

## Possible Extensions (Research Directions)

The current structure is intentionally designed to support:

-   rolling-window dynamic networks,
    
-   weighted graphs using raw correlations,
    
-   supervised learning objectives (returns, volatility, risk measures),
    
-   comparison between GAT, GCN, and GraphSAGE,
    
-   integration with traditional econometric baselines.
    

----------

## License

This project is released under the MIT License. See the `LICENSE` file for details.