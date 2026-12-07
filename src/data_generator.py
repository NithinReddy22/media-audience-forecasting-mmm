"""Synthetic Cross-Platform Media Audience & Ad-Spend Dataset Generator.

Generates 547,500+ granular daily impression/panel-cell records across
multiple DMAs, demographic segments, and paid media channels with realistic
seasonality, geometric adstock carryover, Hill diminishing returns, and
Nielsen-style demographic panel weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DMAS = ["New York", "Los Angeles", "Chicago", "Dallas", "Atlanta", "Seattle"]
DMA_WEIGHTS = {
    "New York": 1.45,
    "Los Angeles": 1.30,
    "Chicago": 1.05,
    "Dallas": 0.95,
    "Atlanta": 0.85,
    "Seattle": 0.75,
}

DEMOGRAPHICS = ["A18-34", "A25-54", "A35-64", "A55+"]
DEMO_PANEL_WEIGHTS = {
    "A18-34": 1.18,
    "A25-54": 1.32,
    "A35-64": 1.05,
    "A55+": 0.92,
}

CHANNELS = ["linear_tv", "ctv_streaming", "paid_social", "paid_search", "display"]

CHANNEL_ADSTOCK_DECAY = {
    "linear_tv": 0.65,
    "ctv_streaming": 0.50,
    "paid_social": 0.30,
    "paid_search": 0.15,
    "display": 0.25,
}

# True underlying channel parameters for attribution validation
CHANNEL_PARAMS = {
    "linear_tv": {"alpha": 1.4, "gamma": 4200.0, "coef": 18500.0, "cpm": 22.0},
    "ctv_streaming": {"alpha": 1.6, "gamma": 3200.0, "coef": 21500.0, "cpm": 26.0},
    "paid_social": {"alpha": 1.3, "gamma": 1900.0, "coef": 11500.0, "cpm": 12.0},
    "paid_search": {"alpha": 1.5, "gamma": 1400.0, "coef": 9200.0, "cpm": 15.0},
    "display": {"alpha": 1.2, "gamma": 1500.0, "coef": 5400.0, "cpm": 6.5},
}


@dataclass
class GenerationResult:
    df: pd.DataFrame
    row_count: int
    elapsed_seconds: float
    output_path: Path | None = None


def geometric_adstock(series: np.ndarray, decay: float) -> np.ndarray:
    """Apply geometric carryover decay along axis 0."""
    out = np.empty_like(series, dtype=np.float64)
    out[0] = series[0]
    for t in range(1, len(series)):
        out[t] = series[t] + decay * out[t - 1]
    return out


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Apply Hill diminishing-returns saturation curve."""
    x_pos = np.maximum(x, 0.0)
    num = np.power(x_pos, alpha)
    den = num + np.power(gamma, alpha)
    return np.where(den > 0, num / den, 0.0)


def generate_media_dataset(
    n_days: int = 1095,
    n_panel_cohorts: int = 5,
    start_date: str = "2023-01-01",
    seed: int = 42,
    save_path: str | Path | None = None,
) -> GenerationResult:
    """Generate a realistic 500k+ row cross-platform media dataset.

    Grid size: n_days * 6 DMAs * 4 Demos * 5 Channels * n_panel_cohorts.
    With defaults (1095 * 6 * 4 * 5 * 5): 657,000 impression/panel rows!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Seasonal multipliers: Q4 holiday peak + spring upfronts + weekend lift
    day_of_year = dates.day_of_year.to_numpy()
    day_of_week = dates.day_of_week.to_numpy()
    yearly_season = 1.0 + 0.22 * np.sin(2 * np.pi * (day_of_year - 250) / 365.25)
    q4_boost = np.where((dates.month == 11) | (dates.month == 12), 1.25, 1.0)
    weekend_boost = np.where(day_of_week >= 4, 1.12, 0.96)
    macro_trend = np.linspace(0.92, 1.16, n_days)

    records: list[pd.DataFrame] = []

    for dma in DMAS:
        dma_scale = DMA_WEIGHTS[dma]
        for demo in DEMOGRAPHICS:
            demo_weight = DEMO_PANEL_WEIGHTS[demo]
            # Demo-specific channel affinity
            ctv_affinity = 1.30 if demo in ("A18-34", "A25-54") else 0.72
            linear_affinity = 1.35 if demo in ("A35-64", "A55+") else 0.75
            social_affinity = 1.40 if demo == "A18-34" else (1.05 if demo == "A25-54" else 0.65)

            # Generate daily channel spend per DMA-Demo cell
            cell_spend = {}
            cell_adstock_effect = np.zeros(n_days, dtype=np.float64)

            for ch in CHANNELS:
                base_spend = {
                    "linear_tv": 2600.0 * linear_affinity,
                    "ctv_streaming": 2200.0 * ctv_affinity,
                    "paid_social": 1100.0 * social_affinity,
                    "paid_search": 850.0,
                    "display": 750.0,
                }[ch] * dma_scale

                # Pulsed flighting + noise + seasonality
                flight_pulse = 0.70 + 0.60 * (
                    0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n_days) / 28.0 + rng.uniform(0, 2 * np.pi))
                )
                spend = (
                    base_spend
                    * yearly_season
                    * q4_boost
                    * flight_pulse
                    * rng.lognormal(mean=0.0, sigma=0.22, size=n_days)
                )
                cell_spend[ch] = spend

                adstocked = geometric_adstock(spend, CHANNEL_ADSTOCK_DECAY[ch])
                params = CHANNEL_PARAMS[ch]
                sat = hill_saturation(adstocked, params["alpha"], params["gamma"] * dma_scale)
                cell_adstock_effect += params["coef"] * dma_scale * sat

            # Organic baseline viewership + noise
            organic_reach = (
                28000.0
                * dma_scale
                * macro_trend
                * yearly_season
                * weekend_boost
                * rng.normal(1.0, 0.035, size=n_days)
            )
            total_cell_reach = np.maximum(organic_reach + cell_adstock_effect, 500.0)

            # Expand into cohort-channel impression logs (657,000 rows default)
            for cohort_id in range(1, n_panel_cohorts + 1):
                cohort_jitter = rng.normal(1.0, 0.04, size=n_days)
                panel_wt = demo_weight * rng.uniform(0.90, 1.10)
                for ch in CHANNELS:
                    params = CHANNEL_PARAMS[ch]
                    ch_spend = cell_spend[ch] / n_panel_cohorts
                    impressions = (ch_spend / params["cpm"]) * 1000.0 * rng.normal(1.0, 0.05, size=n_days)
                    ch_share_reach = (
                        total_cell_reach
                        * (ch_spend / np.sum([cell_spend[c] / n_panel_cohorts for c in CHANNELS], axis=0))
                        / n_panel_cohorts
                    ) * cohort_jitter

                    records.append(
                        pd.DataFrame(
                            {
                                "date": dates,
                                "dma": dma,
                                "demographic": demo,
                                "panel_cohort": cohort_id,
                                "channel": ch,
                                "ad_spend_usd": np.round(ch_spend, 2),
                                "impressions": np.round(np.maximum(impressions, 10.0)).astype(np.int64),
                                "panel_weight": round(panel_wt, 4),
                                "reach_persons": np.round(np.maximum(ch_share_reach, 50.0), 1),
                                "grps": np.round((impressions / (1_000_000 * dma_scale)) * 100.0, 3),
                            }
                        )
                    )

    df = pd.concat(records, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])

    out_path: Path | None = None
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix == ".parquet":
            df.to_parquet(out_path, index=False)
        else:
            df.to_csv(out_path, index=False)

    elapsed = time.perf_counter() - t0
    return GenerationResult(df=df, row_count=len(df), elapsed_seconds=elapsed, output_path=out_path)


if __name__ == "__main__":
    res = generate_media_dataset(save_path="data/raw/media_impressions.parquet")
    print(f"Generated {res.row_count:,} rows in {res.elapsed_seconds:.2f}s -> {res.output_path}")
