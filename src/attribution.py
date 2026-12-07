"""SHAP Explainability & Media Mix Modeling (MMM) Attribution Engine.

Computes exact TreeSHAP attributions for the trained LightGBM forecasting model,
quantifies channel incremental audience contribution %, marginal ROI / cost per
1,000 incremental reach persons, and generates publication-ready diagnostic plots.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.data_generator import CHANNELS


@dataclass
class AttributionResult:
    channel_roi_df: pd.DataFrame
    shap_importance_df: pd.DataFrame
    shap_values: np.ndarray
    explain_df: pd.DataFrame


def compute_shap_mmm_attribution(
    model: lgb.LGBMRegressor,
    features_df: pd.DataFrame,
    feature_columns: list[str],
    sample_size: int = 2000,
    seed: int = 42,
) -> AttributionResult:
    """Compute TreeSHAP feature attributions and aggregate per-channel MMM ROI."""
    rng = np.random.default_rng(seed)
    if len(features_df) > sample_size:
        idx = np.sort(rng.choice(len(features_df), size=sample_size, replace=False))
        explain_df = features_df.iloc[idx].reset_index(drop=True)
    else:
        explain_df = features_df.reset_index(drop=True)

    X_explain = explain_df[feature_columns]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_explain)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_vals = np.asarray(shap_vals, dtype=np.float64)

    # Global feature importance (mean |SHAP|)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_importance_df = (
        pd.DataFrame({"feature": feature_columns, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Aggregate channel-level SHAP contributions across spend, adstock, and saturation features
    col_to_idx = {col: i for i, col in enumerate(feature_columns)}
    channel_rows: list[dict] = []
    total_abs_media_shap = 0.0

    raw_channel_contrib: dict[str, float] = {}
    for ch in CHANNELS:
        related_cols = [
            c
            for c in (
                f"spend_{ch}",
                f"adstock_{ch}",
                f"sat_{ch}",
                f"spend_{ch}_roll_7d",
            )
            if c in col_to_idx
        ]
        ch_shap_sum = np.sum(
            [np.abs(shap_vals[:, col_to_idx[c]]) for c in related_cols], axis=0
        )
        mean_contrib = float(np.mean(ch_shap_sum))
        raw_channel_contrib[ch] = mean_contrib
        total_abs_media_shap += mean_contrib

    for ch in CHANNELS:
        total_spend = float(explain_df[f"spend_{ch}"].sum())
        # Incremental reach attributed across the sampled DMA-days
        related_cols = [
            c
            for c in (
                f"spend_{ch}",
                f"adstock_{ch}",
                f"sat_{ch}",
                f"spend_{ch}_roll_7d",
            )
            if c in col_to_idx
        ]
        # Shift relative to minimum feature baseline to estimate incremental lift above zero spend
        ch_shap_matrix = np.sum([shap_vals[:, col_to_idx[c]] for c in related_cols], axis=0)
        incremental_reach = float(np.sum(np.maximum(ch_shap_matrix - np.min(ch_shap_matrix), 0.0)))
        share_pct = (
            (raw_channel_contrib[ch] / total_abs_media_shap * 100.0)
            if total_abs_media_shap > 0
            else 0.0
        )
        cost_per_1k_reach = (
            (total_spend / incremental_reach * 1000.0) if incremental_reach > 0 else np.nan
        )
        # Simulated revenue value per reached person ($0.85 LTV proxy) -> ROAS
        marginal_roas = (incremental_reach * 0.85) / total_spend if total_spend > 0 else 0.0

        channel_rows.append(
            {
                "channel": ch,
                "attribution_share_pct": round(share_pct, 2),
                "mean_abs_shap_reach": round(raw_channel_contrib[ch], 2),
                "total_spend_usd": round(total_spend, 2),
                "est_incremental_reach": round(incremental_reach, 1),
                "cost_per_1k_incremental_reach_usd": round(cost_per_1k_reach, 2),
                "estimated_roas": round(marginal_roas, 2),
            }
        )

    channel_roi_df = (
        pd.DataFrame(channel_rows)
        .sort_values("attribution_share_pct", ascending=False)
        .reset_index(drop=True)
    )

    return AttributionResult(
        channel_roi_df=channel_roi_df,
        shap_importance_df=shap_importance_df,
        shap_values=shap_vals,
        explain_df=explain_df,
    )


def save_diagnostic_plots(
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    attribution: AttributionResult,
    output_dir: str | Path = "reports/figures",
) -> list[Path]:
    """Generate clean, portfolio-grade PNG visualizations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. Forecast comparison (NY DMA latest fold + model RMSE bar chart)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ny_last = predictions_df[
        (predictions_df["dma"] == "New York")
        & (predictions_df["fold_id"] == predictions_df["fold_id"].max())
    ].sort_values("date")

    axes[0].plot(ny_last["date"], ny_last["total_reach"], label="Actual Reach", color="#111827", linewidth=2.2)
    axes[0].plot(ny_last["date"], ny_last["pred_LightGBM"], label="LightGBM", color="#2563EB", linewidth=1.8)
    axes[0].plot(ny_last["date"], ny_last["pred_SARIMAX_Exog"], label="SARIMAX", color="#F59E0B", linestyle="--", linewidth=1.5)
    axes[0].plot(ny_last["date"], ny_last["pred_Seasonal_Naive_Baseline"], label="7d Naive", color="#9CA3AF", linestyle=":", linewidth=1.4)
    axes[0].set_title("28-Day Walk-Forward Audience Forecast (New York DMA)")
    axes[0].set_ylabel("Daily Audience Reach (Persons)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=True)

    ordered = metrics_df.sort_values("mape_pct", ascending=True)
    sns.barplot(data=ordered, x="mape_pct", y="model", hue="model", palette="Blues_r", legend=False, ax=axes[1])
    axes[1].set_title("Walk-Forward CV Mean Absolute Percentage Error (MAPE %)")
    axes[1].set_xlabel("MAPE (%) — Lower is Better")
    axes[1].set_ylabel("")
    for i, val in enumerate(ordered["mape_pct"]):
        axes[1].text(val + 0.1, i, f"{val:.2f}%", va="center", fontsize=9)

    fig.tight_layout()
    p1 = out / "forecast_comparison.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Top 12 SHAP Feature Importance
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top_shap = attribution.shap_importance_df.head(12).iloc[::-1]
    ax.barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#0EA5E9")
    ax.set_title("LightGBM Audience Model — Top 12 Drivers (Mean |SHAP| Reach Impact)")
    ax.set_xlabel("Mean |SHAP Value| (Audience Reach Persons)")
    fig.tight_layout()
    p2 = out / "shap_feature_importance.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)

    # 3. Channel Attribution Share & Estimated ROAS
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ch_df = attribution.channel_roi_df
    sns.barplot(data=ch_df, x="attribution_share_pct", y="channel", hue="channel", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("MMM Channel Attribution Share (%)")
    axes[0].set_xlabel("Share of Media-Driven Reach Variance (%)")
    axes[0].set_ylabel("")

    sns.barplot(data=ch_df, x="estimated_roas", y="channel", hue="channel", palette="magma", legend=False, ax=axes[1])
    axes[1].set_title("Estimated Incremental Channel ROAS (SHAP-Attributed)")
    axes[1].set_xlabel("Return on Ad Spend (x)")
    axes[1].set_ylabel("")

    fig.tight_layout()
    p3 = out / "channel_roi_attribution.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)

    return saved
