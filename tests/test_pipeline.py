"""Unit and integration tests for the Media Audience Forecasting & MMM Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.attribution import compute_shap_mmm_attribution
from src.data_generator import generate_media_dataset, geometric_adstock, hill_saturation
from src.etl_pipeline import run_etl_pipeline
from src.forecasting import build_walk_forward_folds, run_walk_forward_benchmark


def test_adstock_and_hill_properties() -> None:
    x = np.array([100.0, 0.0, 0.0, 0.0])
    adst = geometric_adstock(x, decay=0.5)
    assert np.allclose(adst, [100.0, 50.0, 25.0, 12.5])

    sat_low = hill_saturation(np.array([100.0]), alpha=1.5, gamma=500.0)[0]
    sat_high = hill_saturation(np.array([5000.0]), alpha=1.5, gamma=500.0)[0]
    assert 0.0 < sat_low < sat_high < 1.0


def test_end_to_end_pipeline_and_no_leakage() -> None:
    # Fast subset (450 days -> 270,000 rows) for rapid unit verification
    gen = generate_media_dataset(n_days=450, n_panel_cohorts=3, seed=7)
    assert gen.row_count == 450 * 6 * 4 * 5 * 3
    assert {"date", "dma", "demographic", "channel", "ad_spend_usd", "reach_persons"}.issubset(
        gen.df.columns
    )

    etl = run_etl_pipeline(gen.df, sql_path="sql/feature_engineering.sql")
    fdf = etl.features_df
    assert len(fdf) > 0
    assert "adstock_linear_tv" in fdf.columns
    assert "sat_ctv_streaming" in fdf.columns

    # Verify strict walk-forward fold ordering (train_end < test_start <= test_end)
    folds = build_walk_forward_folds(fdf["date"], n_folds=2, horizon_days=14, min_train_days=250)
    assert len(folds) == 2
    for fold in folds:
        assert fold.train_end_date < fold.test_start_date <= fold.test_end_date

    bench = run_walk_forward_benchmark(fdf, n_folds=2, horizon_days=14, seed=7)
    assert "LightGBM" in set(bench.metrics_df["model"])
    assert "SARIMAX_Exog" in set(bench.metrics_df["model"])

    lgbm_mape = float(bench.metrics_df.loc[bench.metrics_df["model"] == "LightGBM", "mape_pct"].iloc[0])
    naive_mape = float(
        bench.metrics_df.loc[bench.metrics_df["model"] == "Seasonal_Naive_Baseline", "mape_pct"].iloc[0]
    )
    assert lgbm_mape < naive_mape

    attr = compute_shap_mmm_attribution(
        model=bench.best_lgbm_model,
        features_df=fdf,
        feature_columns=bench.feature_columns,
        sample_size=200,
        seed=7,
    )
    assert np.isclose(attr.channel_roi_df["attribution_share_pct"].sum(), 100.0, atol=0.5)
