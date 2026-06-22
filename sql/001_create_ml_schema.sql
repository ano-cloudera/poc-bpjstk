-- =============================================================================
-- ML Schema DDL
-- Cloudera AI Workbench PoC — Machine Learning Forecasting Lane
-- =============================================================================
-- Run order: this file must be executed before 002_create_rag_schema.sql
--
-- Execution:
--   impala-shell -f sql/001_create_ml_schema.sql
--   OR execute statements via impyla from a CAI Session.
--
-- TODO (CAI environment): Confirm database/schema names with your Cloudera
--   Data Platform admin. These must match the names in Impala after creation.
--   Adjust LOCATION clauses if your cluster requires explicit HDFS paths.
-- =============================================================================


-- =============================================================================
-- Databases (schemas)
-- =============================================================================

CREATE DATABASE IF NOT EXISTS ml_raw
COMMENT 'Raw operational time series data ingested from source systems';

CREATE DATABASE IF NOT EXISTS ml_curated
COMMENT 'Cleaned and curated operational data output from preprocessing job';

CREATE DATABASE IF NOT EXISTS ml_feature
COMMENT 'Engineered feature tables used for model training';

CREATE DATABASE IF NOT EXISTS ml_serving
COMMENT 'Published forecast results consumed by the Forecast Tool';


-- =============================================================================
-- ml_raw.operational_timeseries
-- Raw source data — never modified after ingestion.
-- =============================================================================
CREATE TABLE IF NOT EXISTS ml_raw.operational_timeseries (
    record_id          STRING        COMMENT 'Unique record identifier (UUID)',
    unit_id            STRING        COMMENT 'Operational unit identifier (e.g. OPS001)',
    activity_date      DATE          COMMENT 'Date of the operational activity record',
    active_workforce   DOUBLE        COMMENT 'Number of active workforce on this date',
    activity_count     DOUBLE        COMMENT 'Total operational activity count for the unit',
    region             STRING        COMMENT 'Region or area classification',
    source_system      STRING        COMMENT 'Source system identifier for lineage tracking',
    ingested_at        TIMESTAMP     COMMENT 'Timestamp when this record was loaded'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- ml_curated.workforce_daily_agg
-- Output of the Data Preprocessing Job (jobs/ml_preprocess_job.py).
-- Contains cleaned, aggregated, filtered records ready for feature engineering.
-- =============================================================================
CREATE TABLE IF NOT EXISTS ml_curated.workforce_daily_agg (
    unit_id              STRING    COMMENT 'Operational unit identifier',
    activity_date        DATE      COMMENT 'Daily aggregation date',
    active_workforce     DOUBLE    COMMENT 'Cleaned active workforce count',
    activity_count       DOUBLE    COMMENT 'Cleaned activity count',
    region               STRING    COMMENT 'Region classification',
    is_missing_imputed   BOOLEAN   COMMENT 'True if value was imputed for a missing record',
    curated_at           TIMESTAMP COMMENT 'Timestamp when this curated record was written'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- ml_feature.workforce_feature_store
-- Output of the Transformation and Feature Engineering Job
-- (jobs/ml_transform_job.py). All model training reads from this table.
-- =============================================================================
CREATE TABLE IF NOT EXISTS ml_feature.workforce_feature_store (
    unit_id                    STRING    COMMENT 'Operational unit identifier',
    activity_date              DATE      COMMENT 'Feature reference date',
    active_workforce           DOUBLE    COMMENT 'Target variable: active workforce on this date',

    -- Lag features
    lag_1                      DOUBLE    COMMENT 'Active workforce 1 day prior',
    lag_7                      DOUBLE    COMMENT 'Active workforce 7 days prior',
    lag_14                     DOUBLE    COMMENT 'Active workforce 14 days prior',

    -- Rolling statistics
    rolling_mean_7             DOUBLE    COMMENT '7-day rolling mean of active workforce',
    rolling_std_7              DOUBLE    COMMENT '7-day rolling standard deviation',
    rolling_mean_14            DOUBLE    COMMENT '14-day rolling mean of active workforce',
    rolling_mean_30            DOUBLE    COMMENT '30-day rolling mean of active workforce',

    -- Calendar features
    day_of_week                INT       COMMENT 'Day of week (0=Monday, 6=Sunday)',
    week_of_year               INT       COMMENT 'ISO week number',
    month                      INT       COMMENT 'Calendar month (1-12)',
    is_holiday                 BOOLEAN   COMMENT 'True if date is a public holiday',

    -- Trend and seasonality
    trend                      DOUBLE    COMMENT 'Linear trend component',
    seasonality_fourier_sin_1  DOUBLE    COMMENT 'First Fourier sine term for yearly seasonality',
    seasonality_fourier_cos_1  DOUBLE    COMMENT 'First Fourier cosine term for yearly seasonality',

    -- Metadata
    feature_set_version        STRING    COMMENT 'Version tag for this feature set (for reproducibility)',
    created_at                 TIMESTAMP COMMENT 'Timestamp when this feature row was written'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');


-- =============================================================================
-- ml_serving.workforce_forecast_result
-- Published forecast output written by the Scoring and Publishing Job
-- (jobs/ml_scoring_job.py). This is the primary source for the Forecast Tool.
--
-- Schema matches BRD Section 13.1 exactly.
-- =============================================================================
CREATE TABLE IF NOT EXISTS ml_serving.workforce_forecast_result (
    forecast_id                 STRING    COMMENT 'Unique forecast record identifier (UUID)',
    unit_id                     STRING    COMMENT 'Operational unit this forecast applies to',
    forecast_date               DATE      COMMENT 'The date being forecast (future date)',
    forecast_horizon            INT       COMMENT 'Horizon in days from the scoring reference date',
    predicted_active_workforce  DOUBLE    COMMENT 'Model prediction: active workforce count',
    lower_bound                 DOUBLE    COMMENT 'Lower confidence bound (optional, null if not computed)',
    upper_bound                 DOUBLE    COMMENT 'Upper confidence bound (optional, null if not computed)',
    model_version               STRING    COMMENT 'Model artifact version that produced this forecast',
    generated_at                TIMESTAMP COMMENT 'Timestamp when this forecast was written'
)
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');
