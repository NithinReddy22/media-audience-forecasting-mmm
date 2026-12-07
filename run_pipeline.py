"""End-to-End Orchestrator for Cross-Platform Media Audience Forecasting & MMM."""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.attribution import compute_shap_mmm_attribution, save_diagnostic_plots
from src.data_generator import generate_media_dataset
from src.etl_pipeline import run_etl_pipeline
from src.forecasting import run_walk_forward_benchmark


def main() -> None:
    t_total = time.perf_counter()

    print("[1/4] Generating 657,000+ cross-platform media impression & panel logs...")
    gen_res = generate_media_dataset(
        n_days=1095,
        n_panel_cohorts=5,
        seed=42,
        save_path="data/raw/media_impressions.parquet",
    )
    print(f"      -> {gen_res.row_count:,} rows generated in {gen_res.elapsed_seconds:.2f}s")

    print("[2/4] Running DuckDB SQL window ETL + adstock/Hill saturation pipeline...")
    etl_res = run_etl_pipeline(
        raw_df=gen_res.df,
        sql_path="sql/feature_engineering.sql",
        save_path="data/processed/dma_daily_features.parquet",
    )
    print(
        f"      -> {etl_res.raw_row_count:,} raw rows -> {etl_res.feature_row_count:,} DMA-day feature rows "
        f"(SQL: {etl_res.sql_elapsed_seconds:.2f}s, Total ETL: {etl_res.total_elapsed_seconds:.2f}s)"
    )

    print("[3/4] Running Walk-Forward Time-Series Cross-Validation (4 folds x 28-day horizon)...")
    t_fc = time.perf_counter()
    benchmark = run_walk_forward_benchmark(etl_res.features_df, n_folds=4, horizon_days=28, seed=42)
    fc_elapsed = time.perf_counter() - t_fc
    print(f"      -> Walk-forward benchmark complete in {fc_elapsed:.2f}s")
    print("\n--- Walk-Forward CV Model Comparison ---")
    print(benchmark.metrics_df.to_string(index=False))

    print("\n[4/4] Computing TreeSHAP MMM Attribution & generating reports...")
    attribution = compute_shap_mmm_attribution(
        model=benchmark.best_lgbm_model,
        features_df=etl_res.features_df,
        feature_columns=benchmark.feature_columns,
        sample_size=2000,
        seed=42,
    )
    print("\n--- SHAP-Attributed Channel MMM & ROAS ---")
    print(attribution.channel_roi_df.to_string(index=False))

    plot_paths = save_diagnostic_plots(
        metrics_df=benchmark.metrics_df,
        predictions_df=benchmark.predictions_df,
        attribution=attribution,
        output_dir="reports/figures",
    )

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    benchmark.metrics_df.to_csv(reports_dir / "model_benchmark.csv", index=False)
    attribution.channel_roi_df.to_csv(reports_dir / "channel_attribution.csv", index=False)
    attribution.shap_importance_df.to_csv(reports_dir / "shap_importance.csv", index=False)

    total_elapsed = time.perf_counter() - t_total
    baseline_row = benchmark.metrics_df[benchmark.metrics_df["model"] == "Seasonal_Naive_Baseline"].iloc[0]
    best_row = benchmark.metrics_df.iloc[0]

    summary = {
        "raw_impression_rows": int(gen_res.row_count),
        "dma_day_feature_rows": int(etl_res.feature_row_count),
        "etl_sql_seconds": round(etl_res.sql_elapsed_seconds, 3),
        "etl_total_seconds": round(etl_res.total_elapsed_seconds, 3),
        "forecast_cv_seconds": round(fc_elapsed, 3),
        "total_pipeline_seconds": round(total_elapsed, 3),
        "best_model": str(best_row["model"]),
        "baseline_mape_pct": round(float(baseline_row["mape_pct"]), 3),
        "best_model_mape_pct": round(float(best_row["mape_pct"]), 3),
        "mape_reduction_vs_baseline_pct": round(float(best_row["mape_reduction_vs_baseline_pct"]), 2),
        "best_model_rmse": round(float(best_row["rmse"]), 2),
        "best_model_r2": round(float(best_row["r2"]), 4),
        "top_attributed_channel": str(attribution.channel_roi_df.iloc[0]["channel"]),
        "top_channel_share_pct": float(attribution.channel_roi_df.iloc[0]["attribution_share_pct"]),
        "plots": [str(p).replace("\\", "/") for p in plot_paths],
    }
    (reports_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPipeline finished in {total_elapsed:.2f}s. Summary saved to reports/metrics_summary.json")


if __name__ == "__main__":
    main()
