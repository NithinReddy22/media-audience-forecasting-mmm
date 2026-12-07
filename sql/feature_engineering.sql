-- Cross-Platform Media Audience & Ad-Spend Feature Engineering SQL
-- Executed via DuckDB over 657K+ raw impression/panel logs to build
-- daily DMA-level panel-weighted audience & channel spend panels with
-- window functions, rolling averages, and multi-horizon lag features.

WITH daily_cell_agg AS (
    SELECT
        CAST(date AS DATE) AS date,
        dma,
        SUM(reach_persons * panel_weight) / NULLIF(SUM(panel_weight), 0) * COUNT(DISTINCT demographic) * 5 AS weighted_audience_reach,
        SUM(reach_persons) AS total_reach,
        SUM(impressions) AS total_impressions,
        SUM(ad_spend_usd) AS total_ad_spend,
        AVG(panel_weight) AS avg_panel_weight,
        SUM(CASE WHEN channel = 'linear_tv' THEN ad_spend_usd ELSE 0 END) AS spend_linear_tv,
        SUM(CASE WHEN channel = 'ctv_streaming' THEN ad_spend_usd ELSE 0 END) AS spend_ctv_streaming,
        SUM(CASE WHEN channel = 'paid_social' THEN ad_spend_usd ELSE 0 END) AS spend_paid_social,
        SUM(CASE WHEN channel = 'paid_search' THEN ad_spend_usd ELSE 0 END) AS spend_paid_search,
        SUM(CASE WHEN channel = 'display' THEN ad_spend_usd ELSE 0 END) AS spend_display,
        SUM(CASE WHEN channel = 'linear_tv' THEN impressions ELSE 0 END) AS imp_linear_tv,
        SUM(CASE WHEN channel = 'ctv_streaming' THEN impressions ELSE 0 END) AS imp_ctv_streaming,
        SUM(CASE WHEN channel = 'paid_social' THEN impressions ELSE 0 END) AS imp_paid_social,
        SUM(CASE WHEN channel = 'paid_search' THEN impressions ELSE 0 END) AS imp_paid_search,
        SUM(CASE WHEN channel = 'display' THEN impressions ELSE 0 END) AS imp_display
    FROM raw_media_logs
    GROUP BY CAST(date AS DATE), dma
),
windowed_features AS (
    SELECT
        date,
        dma,
        total_reach,
        weighted_audience_reach,
        total_impressions,
        total_ad_spend,
        avg_panel_weight,
        spend_linear_tv,
        spend_ctv_streaming,
        spend_paid_social,
        spend_paid_search,
        spend_display,
        imp_linear_tv,
        imp_ctv_streaming,
        imp_paid_social,
        imp_paid_search,
        imp_display,
        -- Calendar features
        EXTRACT(DOW FROM date) AS day_of_week,
        EXTRACT(MONTH FROM date) AS month,
        EXTRACT(QUARTER FROM date) AS quarter,
        EXTRACT(DOY FROM date) AS day_of_year,
        CASE WHEN EXTRACT(DOW FROM date) IN (5, 6) THEN 1 ELSE 0 END AS is_weekend,
        -- Strict causal lag features (no lookahead leakage)
        LAG(total_reach, 1) OVER (PARTITION BY dma ORDER BY date) AS reach_lag_1d,
        LAG(total_reach, 7) OVER (PARTITION BY dma ORDER BY date) AS reach_lag_7d,
        LAG(total_reach, 14) OVER (PARTITION BY dma ORDER BY date) AS reach_lag_14d,
        LAG(total_reach, 28) OVER (PARTITION BY dma ORDER BY date) AS reach_lag_28d,
        -- Rolling causal averages (prior days only: 1 PRECEDING)
        AVG(total_reach) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS reach_roll_mean_7d,
        AVG(total_reach) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
        ) AS reach_roll_mean_28d,
        STDDEV_SAMP(total_reach) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
        ) AS reach_roll_std_14d,
        -- Rolling 7-day channel spend intensity
        AVG(total_ad_spend) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS spend_roll_mean_7d,
        AVG(spend_linear_tv) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS spend_linear_tv_roll_7d,
        AVG(spend_ctv_streaming) OVER (
            PARTITION BY dma ORDER BY date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS spend_ctv_streaming_roll_7d
    FROM daily_cell_agg
)
SELECT *
FROM windowed_features
WHERE reach_lag_28d IS NOT NULL
ORDER BY dma, date;
