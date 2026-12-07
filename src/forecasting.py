"""Multi-Horizon Time-Series Audience Forecasting with Walk-Forward CV.

Compares:
1. Seasonal Naive Baseline (7-day lag)
2. SARIMAX (Statsmodels state-space model with exogenous media spend)
3. Fourier-Trend GAM / Ridge (Prophet-style additive seasonality + exogenous spend)
4. LightGBM Regressor
5. XGBoost Regressor

All evaluations strictly use expanding-window walk-forward time-series
cross-validation (zero random splits, zero data leakage).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.data_generator import CHANNELS


TARGET_COL = "total_reach"

EXOG_COLS = [f"sat_{ch}" for ch in CHANNELS] + [f"adstock_{ch}" for ch in CHANNELS]

ML_FEATURE_COLS = (
    [
        "reach_lag_1d",
        "reach_lag_7d",
        "reach_lag_14d",
        "reach_lag_28d",
        "reach_roll_mean_7d",
        "reach_roll_mean_28d",
        "reach_roll_std_14d",
        "spend_roll_mean_7d",
        "spend_linear_tv_roll_7d",
        "spend_ctv_streaming_roll_7d",
        "day_of_week",
        "month",
        "quarter",
        "is_weekend",
        "sin_year_1",
        "cos_year_1",
        "sin_year_2",
        "cos_year_2",
        "dma_code",
    ]
    + [f"spend_{ch}" for ch in CHANNELS]
    + [f"adstock_{ch}" for ch in CHANNELS]
    + [f"sat_{ch}" for ch in CHANNELS]
)


@dataclass
class WalkForwardFold:
    fold_id: int
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp


@dataclass
class ForecastingBenchmark:
    metrics_df: pd.DataFrame
    predictions_df: pd.DataFrame
    best_model_name: str
    best_lgbm_model: lgb.LGBMRegressor
    feature_columns: list[str]
    folds: list[WalkForwardFold]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)
    wape = float(np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(y_true), 1.0) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape_pct": mape, "wape_pct": wape, "r2": r2}


def build_walk_forward_folds(
    dates: pd.Series,
    n_folds: int = 4,
    horizon_days: int = 28,
    min_train_days: int = 365,
) -> list[WalkForwardFold]:
    """Construct strict chronological expanding-window walk-forward folds."""
    unique_dates = np.sort(pd.to_datetime(dates).unique())
    total_days = len(unique_dates)
    usable_span = total_days - min_train_days
    step = max(horizon_days, usable_span // n_folds)

    folds: list[WalkForwardFold] = []
    for k in range(n_folds):
        test_end_idx = total_days - (n_folds - 1 - k) * step
        test_start_idx = test_end_idx - horizon_days
        train_end_idx = test_start_idx - 1
        if train_end_idx < min_train_days or test_start_idx < 0:
            continue
        folds.append(
            WalkForwardFold(
                fold_id=len(folds) + 1,
                train_end_date=pd.Timestamp(unique_dates[train_end_idx]),
                test_start_date=pd.Timestamp(unique_dates[test_start_idx]),
                test_end_date=pd.Timestamp(unique_dates[test_end_idx - 1]),
            )
        )
    return folds


def _fit_predict_prophet_style_gam(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dma_list: list[str],
) -> np.ndarray:
    """Prophet-style additive trend + Fourier seasonality + exogenous saturation model."""
    preds = np.zeros(len(test_df), dtype=np.float64)
    gam_cols = [
        "sin_year_1",
        "cos_year_1",
        "sin_year_2",
        "cos_year_2",
        "is_weekend",
    ] + [f"sat_{ch}" for ch in CHANNELS]

    for dma in dma_list:
        tr = train_df[train_df["dma"] == dma].sort_values("date")
        te = test_df[test_df["dma"] == dma].sort_values("date")
        if tr.empty or te.empty:
            continue

        t0 = tr["date"].min()
        tr_t = (tr["date"] - t0).dt.days.to_numpy(dtype=np.float64)[:, None]
        te_t = (te["date"] - t0).dt.days.to_numpy(dtype=np.float64)[:, None]

        # Weekly Fourier terms + piecewise trend basis
        tr_dow = tr["day_of_week"].to_numpy(dtype=np.float64)
        te_dow = te["day_of_week"].to_numpy(dtype=np.float64)

        X_tr = np.hstack(
            [
                tr_t,
                np.sin(2 * np.pi * tr_dow / 7.0)[:, None],
                np.cos(2 * np.pi * tr_dow / 7.0)[:, None],
                tr[gam_cols].to_numpy(dtype=np.float64),
            ]
        )
        X_te = np.hstack(
            [
                te_t,
                np.sin(2 * np.pi * te_dow / 7.0)[:, None],
                np.cos(2 * np.pi * te_dow / 7.0)[:, None],
                te[gam_cols].to_numpy(dtype=np.float64),
            ]
        )

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        model = Ridge(alpha=5.0)
        model.fit(X_tr_s, tr[TARGET_COL].to_numpy(dtype=np.float64))
        preds[test_df["dma"].to_numpy() == dma] = model.predict(X_te_s)

    return preds


def _fit_predict_sarimax(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dma_list: list[str],
) -> np.ndarray:
    """Fit per-DMA SARIMAX(1,1,1)x(1,0,1,7) with exogenous saturated media spend."""
    preds = np.zeros(len(test_df), dtype=np.float64)
    exog_cols = [f"sat_{ch}" for ch in CHANNELS] + ["is_weekend"]

    for dma in dma_list:
        tr = train_df[train_df["dma"] == dma].sort_values("date")
        te = test_df[test_df["dma"] == dma].sort_values("date")
        if tr.empty or te.empty:
            continue

        tr_win = tr.tail(365)
        y_tr = tr_win[TARGET_COL].to_numpy(dtype=np.float64)
        scaler_ex = StandardScaler()
        ex_tr = scaler_ex.fit_transform(tr_win[exog_cols].to_numpy(dtype=np.float64))
        ex_te = scaler_ex.transform(te[exog_cols].to_numpy(dtype=np.float64))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                endog=y_tr,
                exog=ex_tr,
                order=(1, 0, 1),
                seasonal_order=(1, 0, 1, 7),
                trend="ct",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit_res = model.fit(disp=False, maxiter=100)
            fc = fit_res.forecast(steps=len(te), exog=ex_te)

        preds[test_df["dma"].to_numpy() == dma] = np.asarray(fc, dtype=np.float64)

    return preds


def run_walk_forward_benchmark(
    features_df: pd.DataFrame,
    n_folds: int = 4,
    horizon_days: int = 28,
    seed: int = 42,
) -> ForecastingBenchmark:
    """Run expanding-window walk-forward validation across all forecasting models."""
    df = features_df.sort_values(["date", "dma"]).reset_index(drop=True)
    folds = build_walk_forward_folds(df["date"], n_folds=n_folds, horizon_days=horizon_days)
    dma_list = sorted(df["dma"].unique().tolist())

    feature_cols = [c for c in ML_FEATURE_COLS if c in df.columns]
    fold_records: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    last_lgbm_model: lgb.LGBMRegressor | None = None

    for fold in folds:
        train_mask = df["date"] <= fold.train_end_date
        test_mask = (df["date"] >= fold.test_start_date) & (df["date"] <= fold.test_end_date)

        train_df = df.loc[train_mask].copy()
        test_df = df.loc[test_mask].copy()

        X_train = train_df[feature_cols]
        y_train = train_df[TARGET_COL].to_numpy(dtype=np.float64)
        X_test = test_df[feature_cols]
        y_test = test_df[TARGET_COL].to_numpy(dtype=np.float64)

        # 1. Seasonal Naive Baseline (7-day lag)
        pred_naive = test_df["reach_lag_7d"].to_numpy(dtype=np.float64)

        # 2. SARIMAX with exogenous media saturation
        pred_sarimax = _fit_predict_sarimax(train_df, test_df, dma_list)

        # 3. Prophet-style Fourier GAM
        pred_prophet_gam = _fit_predict_prophet_style_gam(train_df, test_df, dma_list)

        # 4. LightGBM Regressor
        lgbm = lgb.LGBMRegressor(
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        )
        lgbm.fit(X_train, y_train)
        pred_lgbm = lgbm.predict(X_test)
        last_lgbm_model = lgbm

        # 5. XGBoost Regressor
        xgbm = xgb.XGBRegressor(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
        )
        xgbm.fit(X_train, y_train)
        pred_xgb = xgbm.predict(X_test)

        model_preds = {
            "Seasonal_Naive_Baseline": pred_naive,
            "SARIMAX_Exog": pred_sarimax,
            "Prophet_Fourier_GAM": pred_prophet_gam,
            "XGBoost": pred_xgb,
            "LightGBM": pred_lgbm,
        }

        for model_name, y_hat in model_preds.items():
            m = compute_metrics(y_test, y_hat)
            fold_records.append(
                {
                    "fold_id": fold.fold_id,
                    "model": model_name,
                    **m,
                }
            )

        fold_pred_df = test_df[["date", "dma", TARGET_COL]].copy()
        fold_pred_df["fold_id"] = fold.fold_id
        for model_name, y_hat in model_preds.items():
            fold_pred_df[f"pred_{model_name}"] = np.round(y_hat, 2)
        pred_frames.append(fold_pred_df)

    fold_df = pd.DataFrame(fold_records)
    summary_df = (
        fold_df.groupby("model", as_index=False)[["rmse", "mae", "mape_pct", "wape_pct", "r2"]]
        .mean()
        .sort_values("rmse")
        .reset_index(drop=True)
    )

    baseline_mape = float(
        summary_df.loc[summary_df["model"] == "Seasonal_Naive_Baseline", "mape_pct"].iloc[0]
    )
    summary_df["mape_reduction_vs_baseline_pct"] = (
        (baseline_mape - summary_df["mape_pct"]) / baseline_mape * 100.0
    ).round(2)

    assert last_lgbm_model is not None
    best_model_name = str(summary_df.iloc[0]["model"])

    return ForecastingBenchmark(
        metrics_df=summary_df,
        predictions_df=pd.concat(pred_frames, ignore_index=True),
        best_model_name=best_model_name,
        best_lgbm_model=last_lgbm_model,
        feature_columns=feature_cols,
        folds=folds,
    )
