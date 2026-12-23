-- =============================================================================
-- Model Monitoring & Risk Governance Mart (Portable ANSI SQL)
-- Author: Devendra Singh Rajawat (devendrasinghr284)
-- Practice: Pinkraj Dev Consultancy Services Pvt. Ltd.
--
-- Expected Relational Inputs:
--   1. model_scoring_events (
--        account_id, cohort_id, cohort_role, scoring_date, segment,
--        bureau_score, dti_foir, ltv_ratio, utilization_pct, delinq_12m_cnt,
--        exposure_amount, score_logit, predicted_pd, scorecard_band,
--        model_decision, override_flag, final_decision,
--        override_direction, override_reason_code
--      )
--   2. vintage_outcomes (
--        account_id, vintage_matured, actual_default
--      )
--
-- Compatibility: ANSI SQL CTEs + standard window functions (SQLite 3.25+,
-- PostgreSQL, Snowflake, DuckDB, BigQuery). Avoids dialect-specific math/log
-- extensions so parity checks run identically across local and warehouse engines.
-- =============================================================================

-- MART_QUERY: cohort_monitoring_summary
WITH joined_cohort AS (
    SELECT
        e.account_id,
        e.cohort_id,
        e.cohort_role,
        e.segment,
        e.exposure_amount,
        e.predicted_pd,
        e.model_decision,
        e.override_flag,
        e.final_decision,
        e.override_direction,
        COALESCE(v.vintage_matured, 0) AS vintage_matured,
        v.actual_default
    FROM model_scoring_events AS e
    LEFT JOIN vintage_outcomes AS v
        ON e.account_id = v.account_id
),
baseline_benchmarks AS (
    SELECT
        AVG(predicted_pd) AS baseline_avg_pd,
        AVG(CASE WHEN vintage_matured = 1 THEN CAST(actual_default AS REAL) END) AS baseline_odr
    FROM joined_cohort
    WHERE cohort_role = 'BASELINE'
)
SELECT
    j.cohort_id,
    j.cohort_role,
    COUNT(*) AS scored_count,
    SUM(CASE WHEN j.vintage_matured = 1 THEN 1 ELSE 0 END) AS matured_count,
    ROUND(SUM(j.exposure_amount), 2) AS total_exposure,
    ROUND(AVG(j.predicted_pd), 6) AS all_avg_predicted_pd,
    ROUND(AVG(CASE WHEN j.vintage_matured = 1 THEN j.predicted_pd END), 6) AS matured_avg_predicted_pd,
    ROUND(AVG(CASE WHEN j.vintage_matured = 1 THEN CAST(j.actual_default AS REAL) END), 6) AS observed_default_rate,
    ROUND(
        (
            AVG(CASE WHEN j.vintage_matured = 1 THEN CAST(j.actual_default AS REAL) END)
            - AVG(CASE WHEN j.vintage_matured = 1 THEN j.predicted_pd END)
        ) * 10000.0,
        2
    ) AS pd_odr_gap_bps,
    ROUND(
        AVG(
            CASE
                WHEN j.vintage_matured = 1 THEN
                    (j.predicted_pd - CAST(j.actual_default AS REAL))
                    * (j.predicted_pd - CAST(j.actual_default AS REAL))
            END
        ),
        6
    ) AS brier_score,
    SUM(j.override_flag) AS override_count,
    ROUND(CAST(SUM(j.override_flag) AS REAL) / COUNT(*), 6) AS override_rate,
    SUM(CASE WHEN j.model_decision = 'DECLINE' AND j.final_decision = 'APPROVE' THEN 1 ELSE 0 END) AS high_risk_upgrade_count,
    ROUND(
        CAST(SUM(CASE WHEN j.model_decision = 'DECLINE' AND j.final_decision = 'APPROVE' THEN 1 ELSE 0 END) AS REAL)
        / COUNT(*),
        6
    ) AS high_risk_upgrade_rate,
    ROUND(b.baseline_avg_pd, 6) AS baseline_avg_pd,
    ROUND(b.baseline_odr, 6) AS baseline_odr
FROM joined_cohort AS j
CROSS JOIN baseline_benchmarks AS b
GROUP BY j.cohort_id, j.cohort_role, b.baseline_avg_pd, b.baseline_odr
ORDER BY j.cohort_id;

-- MART_QUERY: feature_distribution_shift
WITH unpivoted_features AS (
    SELECT cohort_id, cohort_role, 'bureau_score' AS feature_name,
        CASE
            WHEN bureau_score < 640 THEN '1_LT_640'
            WHEN bureau_score < 700 THEN '2_640_699'
            WHEN bureau_score < 760 THEN '3_700_759'
            ELSE '4_760_PLUS'
        END AS feature_bucket,
        CAST(bureau_score AS REAL) AS feature_value
    FROM model_scoring_events
    UNION ALL
    SELECT cohort_id, cohort_role, 'dti_foir' AS feature_name,
        CASE
            WHEN dti_foir < 0.30 THEN '1_LT_0.30'
            WHEN dti_foir < 0.45 THEN '2_0.30_0.45'
            WHEN dti_foir < 0.60 THEN '3_0.45_0.60'
            ELSE '4_0.60_PLUS'
        END AS feature_bucket,
        dti_foir AS feature_value
    FROM model_scoring_events
    UNION ALL
    SELECT cohort_id, cohort_role, 'ltv_ratio' AS feature_name,
        CASE
            WHEN ltv_ratio < 0.40 THEN '1_LT_0.40'
            WHEN ltv_ratio < 0.60 THEN '2_0.40_0.60'
            WHEN ltv_ratio < 0.75 THEN '3_0.60_0.75'
            ELSE '4_0.75_PLUS'
        END AS feature_bucket,
        ltv_ratio AS feature_value
    FROM model_scoring_events
    UNION ALL
    SELECT cohort_id, cohort_role, 'utilization_pct' AS feature_name,
        CASE
            WHEN utilization_pct < 0.30 THEN '1_LT_0.30'
            WHEN utilization_pct < 0.55 THEN '2_0.30_0.55'
            WHEN utilization_pct < 0.75 THEN '3_0.55_0.75'
            ELSE '4_0.75_PLUS'
        END AS feature_bucket,
        utilization_pct AS feature_value
    FROM model_scoring_events
    UNION ALL
    SELECT cohort_id, cohort_role, 'delinq_12m_cnt' AS feature_name,
        CASE
            WHEN delinq_12m_cnt = 0 THEN '1_0_DELINQ'
            WHEN delinq_12m_cnt = 1 THEN '2_1_DELINQ'
            WHEN delinq_12m_cnt = 2 THEN '3_2_DELINQ'
            ELSE '4_3_PLUS_DELINQ'
        END AS feature_bucket,
        CAST(delinq_12m_cnt AS REAL) AS feature_value
    FROM model_scoring_events
),
bucket_counts AS (
    SELECT
        cohort_id,
        cohort_role,
        feature_name,
        feature_bucket,
        COUNT(*) AS bucket_count,
        SUM(COUNT(*)) OVER (PARTITION BY cohort_id, feature_name) AS cohort_feature_total
    FROM unpivoted_features
    GROUP BY cohort_id, cohort_role, feature_name, feature_bucket
),
baseline_shares AS (
    SELECT
        feature_name,
        feature_bucket,
        CAST(bucket_count AS REAL) / cohort_feature_total AS baseline_share
    FROM bucket_counts
    WHERE cohort_role = 'BASELINE'
)
SELECT
    c.cohort_id,
    c.feature_name,
    c.feature_bucket,
    c.bucket_count,
    ROUND(COALESCE(b.baseline_share, 0.0), 6) AS baseline_share,
    ROUND(CAST(c.bucket_count AS REAL) / c.cohort_feature_total, 6) AS current_share,
    ROUND((CAST(c.bucket_count AS REAL) / c.cohort_feature_total) - COALESCE(b.baseline_share, 0.0), 6) AS share_delta
FROM bucket_counts AS c
LEFT JOIN baseline_shares AS b
    ON c.feature_name = b.feature_name
    AND c.feature_bucket = b.feature_bucket
ORDER BY c.cohort_id, c.feature_name, c.feature_bucket;

-- MART_QUERY: calibration_decile_buckets
WITH matured_scored AS (
    SELECT
        e.cohort_id,
        e.account_id,
        e.predicted_pd,
        v.actual_default,
        NTILE(10) OVER (PARTITION BY e.cohort_id ORDER BY e.predicted_pd, e.account_id) AS decile
    FROM model_scoring_events AS e
    INNER JOIN vintage_outcomes AS v
        ON e.account_id = v.account_id
    WHERE v.vintage_matured = 1
      AND v.actual_default IS NOT NULL
),
decile_agg AS (
    SELECT
        cohort_id,
        decile,
        COUNT(*) AS account_count,
        SUM(actual_default) AS observed_defaults,
        AVG(predicted_pd) AS avg_predicted_pd,
        MIN(predicted_pd) AS min_pd,
        MAX(predicted_pd) AS max_pd
    FROM matured_scored
    GROUP BY cohort_id, decile
)
SELECT
    cohort_id,
    decile,
    account_count,
    observed_defaults,
    ROUND(account_count * avg_predicted_pd, 4) AS expected_defaults,
    ROUND(avg_predicted_pd, 6) AS avg_predicted_pd,
    ROUND(CAST(observed_defaults AS REAL) / account_count, 6) AS observed_default_rate,
    ROUND(min_pd, 6) AS min_pd,
    ROUND(max_pd, 6) AS max_pd,
    ROUND(
        (
            (observed_defaults - (account_count * avg_predicted_pd))
            * (observed_defaults - (account_count * avg_predicted_pd))
        ) / CASE
                WHEN account_count * avg_predicted_pd * (1.0 - avg_predicted_pd) > 1e-9
                THEN account_count * avg_predicted_pd * (1.0 - avg_predicted_pd)
                ELSE 1e-9
            END,
        6
    ) AS hl_chi2_contrib
FROM decile_agg
ORDER BY cohort_id, decile;

-- MART_QUERY: override_outcomes_summary
WITH scored_with_outcomes AS (
    SELECT
        e.cohort_id,
        e.override_flag,
        e.override_direction,
        e.override_reason_code,
        e.exposure_amount,
        e.predicted_pd,
        COALESCE(v.vintage_matured, 0) AS vintage_matured,
        v.actual_default
    FROM model_scoring_events AS e
    LEFT JOIN vintage_outcomes AS v
        ON e.account_id = v.account_id
),
cohort_totals AS (
    SELECT
        cohort_id,
        COUNT(*) AS total_cohort_accounts
    FROM model_scoring_events
    GROUP BY cohort_id
)
SELECT
    s.cohort_id,
    s.override_flag,
    s.override_direction,
    s.override_reason_code,
    COUNT(*) AS account_count,
    ROUND(CAST(COUNT(*) AS REAL) / t.total_cohort_accounts, 6) AS cohort_share,
    ROUND(SUM(s.exposure_amount), 2) AS total_exposure,
    ROUND(AVG(s.predicted_pd), 6) AS avg_predicted_pd,
    SUM(CASE WHEN s.vintage_matured = 1 THEN 1 ELSE 0 END) AS matured_count,
    SUM(CASE WHEN s.vintage_matured = 1 THEN COALESCE(s.actual_default, 0) ELSE 0 END) AS matured_defaults,
    ROUND(AVG(CASE WHEN s.vintage_matured = 1 THEN CAST(s.actual_default AS REAL) END), 6) AS observed_default_rate
FROM scored_with_outcomes AS s
INNER JOIN cohort_totals AS t
    ON s.cohort_id = t.cohort_id
GROUP BY
    s.cohort_id,
    s.override_flag,
    s.override_direction,
    s.override_reason_code,
    t.total_cohort_accounts
ORDER BY
    s.cohort_id,
    s.override_flag,
    s.override_direction,
    s.override_reason_code;
