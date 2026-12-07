"""SQL + Python ETL & Media Mix Feature Engineering Pipeline.

Executes DuckDB SQL window transformations over 657K+ raw impression logs,
applies per-DMA geometric adstock decay and Hill diminishing-returns
transformations, and benchmarks pipeline throughput.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.data_generator import (
    CHANNELS,
    CHANNEL_ADSTOCK_DECAY,
    CHANNEL_PARAMS,
    DMA_WEIGHTS,
    geometric_adstock,
    hill_saturation,
)


@dataclass
class ETLResult:
    features_df: pd.DataFrame
    raw_row_count: int
    feature_row_count: int
    sql_elapsed_seconds: float
    total_elapsed_seconds: float


def run_etl_pipeline(
    raw_df: pd.DataFrame,
    sql_path: str | Path = "sql/feature_engineering.sql",
    save_path: str | Path | None = None,
) -> ETLResult:
    """Run DuckDB SQL window aggregations + Python adstock/Hill transforms."""
    t_start = time.perf_counter()
    raw_rows = len(raw_df)

    sql_file = Path(sql_path)
    query = sql_file.read_text(encoding="utf-8")

    t_sql = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    con.register("raw_media_logs", raw_df)
    df = con.execute(query).df()
    con.close()
    sql_elapsed = time.perf_counter() - t_sql

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["dma", "date"]).reset_index(drop=True)

    # Apply per-DMA geometric adstock and Hill saturation curves
    for ch in CHANNELS:
        spend_col = f"spend_{ch}"
        adstock_col = f"adstock_{ch}"
        sat_col = f"sat_{ch}"
        decay = CHANNEL_ADSTOCK_DECAY[ch]
        params = CHANNEL_PARAMS[ch]

        adstock_values = np.zeros(len(df), dtype=np.float64)
        sat_values = np.zeros(len(df), dtype=np.float64)

        for dma, idx in df.groupby("dma", sort=False).groups.items():
            pos = np.asarray(list(idx), dtype=np.int64)
            dma_scale = DMA_WEIGHTS.get(str(dma), 1.0)
            raw_spend = df.loc[pos, spend_col].to_numpy(dtype=np.float64)
            adst = geometric_adstock(raw_spend, decay=decay)
            sat = hill_saturation(adst, alpha=params["alpha"], gamma=params["gamma"] * dma_scale)
            adstock_values[pos] = adst
            sat_values[pos] = sat

        df[adstock_col] = adstock_values
        df[sat_col] = sat_values

    # Fourier cyclical encodings for annual seasonality
    doy = df["day_of_year"].to_numpy(dtype=np.float64)
    for k in (1, 2):
        df[f"sin_year_{k}"] = np.sin(2.0 * np.pi * k * doy / 365.25)
        df[f"cos_year_{k}"] = np.cos(2.0 * np.pi * k * doy / 365.25)

    # One-hot encode DMA for tabular ML models
    df["dma_code"] = df["dma"].astype("category").cat.codes
    dma_dummies = pd.get_dummies(df["dma"], prefix="dma", dtype=float)
    df = pd.concat([df, dma_dummies], axis=1)

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

    total_elapsed = time.perf_counter() - t_start
    return ETLResult(
        features_df=df,
        raw_row_count=raw_rows,
        feature_row_count=len(df),
        sql_elapsed_seconds=sql_elapsed,
        total_elapsed_seconds=total_elapsed,
    )
