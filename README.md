# Cross-Platform Media Audience Forecasting & Attribution Engine (MMM)

An end-to-end **Audience Forecasting & Media Mix Modeling (MMM)** pipeline built with **DuckDB SQL**, **Python**, **LightGBM**, **XGBoost**, **SARIMAX**, **Fourier Additive GAM**, and **TreeSHAP**—modeling TV/CTV/Digital viewership dynamics, demographic panel weighting, geometric adstock carryover, Hill diminishing-returns saturation, and channel-level ROI attribution.

> **Why Synthetic Data?** A controlled data-generating process (with known geometric adstock decay $\theta$, Hill saturation parameters $\alpha, \gamma$, and demographic panel weights) was intentionally used so we can mathematically verify parameter recovery, strict walk-forward leakage immunity, and channel attribution fidelity against known ground truth—eliminating unobserved confounding during engine validation.

![Walk-Forward Forecast Comparison](reports/figures/forecast_comparison.png)
![Channel Attribution & ROAS](reports/figures/channel_roi_attribution.png)
![SHAP Feature Importance](reports/figures/shap_feature_importance.png)

---

## Key Measured Results & Resume Metrics

| Metric | Measured Result |
|---|---|
| **Dataset Scale** | **657,000** impression & panel-cohort logs across 6 US DMAs, 4 demographics, and 5 channels (`1,095` days) |
| **SQL + Python ETL Runtime** | **0.12s** DuckDB SQL window aggregation / **0.17s** total ETL (`27.92s` full pipeline end-to-end) |
| **Forecast Accuracy (Walk-Forward CV)** | LightGBM achieved **1.47% MAPE** (RMSE `5,879.63`, $R^2$ `0.9926`), reducing MAPE by **38.77%** over the 7-day seasonal naive baseline (`2.41%`) |
| **Top Attributed Channel (SHAP MMM)** | **CTV / Streaming (`38.80%`)** of media-driven reach variance, followed by **Paid Social (`22.06%`)** and **Linear TV (`20.40%`)** |

---

## Architecture & Methodology

1. **Realistic Cross-Platform Panel Data Simulation ([`src/data_generator.py`](src/data_generator.py))**
   - Generates **657,000** daily panel-cohort impression logs across 5 channels (`linear_tv`, `ctv_streaming`, `paid_social`, `paid_search`, `display`), 6 DMAs (`New York`, `Los Angeles`, `Chicago`, `Dallas`, `Atlanta`, `Seattle`), and 4 Nielsen-style demographic groups (`A18-34`, `A25-54`, `A35-64`, `A55+`) with demographic panel weights, Q4/weekend seasonality, geometric adstock decay, and Hill saturation curves.
2. **SQL Window + Python Adstock ETL ([`sql/feature_engineering.sql`](sql/feature_engineering.sql), [`src/etl_pipeline.py`](src/etl_pipeline.py))**
   - **DuckDB SQL** executes panel-weighted reach aggregation, causal lag features (`1d`, `7d`, `14d`, `28d`), and strictly causal rolling window statistics (`ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING`) with zero lookahead leakage.
   - **Python** applies per-DMA geometric adstock decay ($x_t^{\text{ad}} = x_t + \theta x_{t-1}$) and Hill saturation ($\frac{x^\alpha}{x^\alpha + \gamma^\alpha}$) transformations.
3. **Walk-Forward Time-Series Cross-Validation ([`src/forecasting.py`](src/forecasting.py))**
   - Evaluates 5 models across **4 expanding-window walk-forward folds** (28-day forecast horizon per fold, zero random splitting):

| Model | RMSE | MAE | MAPE (%) | WAPE (%) | $R^2$ | MAPE Reduction vs. Baseline |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM** | **5,879.63** | **4,348.47** | **1.47%** | **1.51%** | **0.9926** | **+38.77%** |
| **XGBoost** | 5,904.79 | 4,415.54 | 1.50% | 1.53% | 0.9925 | +37.66% |
| **Prophet-Style Fourier GAM** | 6,745.37 | 5,320.20 | 1.78% | 1.79% | 0.9905 | +26.01% |
| Seasonal Naive Baseline (7d) | 9,220.19 | 6,889.43 | 2.41% | 2.42% | 0.9802 | 0.00% |
| SARIMAX (Exogenous) | 9,536.73 | 7,320.69 | 2.54% | 2.58% | 0.9791 | -5.46% |

4. **SHAP Explainability & Channel MMM Attribution ([`src/attribution.py`](src/attribution.py))**
   - Uses `shap.TreeExplainer` to decompose reach predictions into channel-level marginal contributions, incremental cost per 1,000 reach (`$/1K Reach`), and estimated ROAS:

| Channel | Attribution Share (%) | Mean \|SHAP\| Reach | Cost / 1K Incremental Reach | Est. ROAS |
|---|---:|---:|---:|---:|
| `ctv_streaming` | 38.80% | 2,872.45 | $1,726.10 | 0.49x |
| `paid_social` | 22.06% | 1,633.16 | $918.41 | 0.93x |
| `linear_tv` | 20.40% | 1,510.61 | $2,920.14 | 0.29x |
| `paid_search` | 14.99% | 1,109.77 | $1,188.86 | 0.71x |
| `display` | 3.75% | 277.79 | $2,983.39 | 0.28x |

---

## Quickstart

```bash
pip install -r requirements.txt
python run_pipeline.py
pytest -v
```
