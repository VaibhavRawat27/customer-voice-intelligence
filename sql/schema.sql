-- Analytical Data Warehouse Star Schema
-- AI-Powered Customer Voice Intelligence and Business Decision Platform

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_customer (
    customer_key INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL UNIQUE,
    customer_tier TEXT NOT NULL,
    region TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    tenure_band TEXT NOT NULL,
    monthly_revenue_usd REAL NOT NULL,
    revenue_tier TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_channel (
    channel_key INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_name TEXT NOT NULL UNIQUE,
    channel_group TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_product (
    product_key INTEGER PRIMARY KEY AUTOINCREMENT,
    product_area TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY, -- YYYYMMDD
    full_date TEXT NOT NULL UNIQUE,
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    month_name TEXT NOT NULL,
    week_of_year INTEGER NOT NULL,
    day_of_week TEXT NOT NULL,
    is_weekend INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_topic (
    topic_key INTEGER PRIMARY KEY,
    topic_label TEXT NOT NULL,
    top_terms TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_customer_voice (
    voice_key INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id TEXT NOT NULL UNIQUE,
    customer_key INTEGER NOT NULL,
    channel_key INTEGER NOT NULL,
    product_key INTEGER NOT NULL,
    date_key INTEGER NOT NULL,
    topic_key INTEGER,
    cluster_id INTEGER,
    cluster_persona TEXT,
    timestamp TEXT NOT NULL,
    cleaned_feedback TEXT NOT NULL,
    preprocessed_tokens TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    upvotes INTEGER NOT NULL DEFAULT 0,
    downvotes INTEGER NOT NULL DEFAULT 0,
    net_votes INTEGER NOT NULL DEFAULT 0,
    engagement_total INTEGER NOT NULL DEFAULT 0,
    approval_ratio REAL NOT NULL DEFAULT 0.5,
    csat_score REAL NOT NULL,
    resolution_hours REAL NOT NULL,
    sla_breach_flag INTEGER NOT NULL DEFAULT 0,
    revenue_at_risk_usd REAL NOT NULL DEFAULT 0.0,
    churned_flag INTEGER NOT NULL DEFAULT 0,
    vader_compound REAL NOT NULL,
    vader_label TEXT NOT NULL,
    sentiment_score_5pt REAL NOT NULL,
    ml_sentiment_label TEXT,
    ml_confidence REAL,
    priority_score REAL DEFAULT 0.0,
    priority_tier TEXT DEFAULT 'Low',
    dq_status TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    FOREIGN KEY (customer_key) REFERENCES dim_customer(customer_key),
    FOREIGN KEY (channel_key) REFERENCES dim_channel(channel_key),
    FOREIGN KEY (product_key) REFERENCES dim_product(product_key),
    FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (topic_key) REFERENCES dim_topic(topic_key)
);

CREATE INDEX IF NOT EXISTS idx_fact_date ON fact_customer_voice(date_key);
CREATE INDEX IF NOT EXISTS idx_fact_channel ON fact_customer_voice(channel_key);
CREATE INDEX IF NOT EXISTS idx_fact_product ON fact_customer_voice(product_key);
CREATE INDEX IF NOT EXISTS idx_fact_topic ON fact_customer_voice(topic_key);
CREATE INDEX IF NOT EXISTS idx_fact_sentiment ON fact_customer_voice(vader_label);

CREATE VIEW IF NOT EXISTS vw_kpi_by_channel AS
SELECT
    c.channel_name,
    c.channel_group,
    COUNT(*) AS total_records,
    ROUND(AVG(f.sentiment_score_5pt), 2) AS avg_sentiment_5pt,
    ROUND(AVG(f.csat_score), 2) AS avg_csat,
    ROUND(AVG(f.resolution_hours), 2) AS avg_resolution_hours,
    ROUND(100.0 * AVG(f.sla_breach_flag), 2) AS sla_breach_pct,
    ROUND(100.0 * AVG(f.churned_flag), 2) AS churn_rate_pct,
    ROUND(SUM(f.revenue_at_risk_usd), 2) AS total_revenue_at_risk_usd,
    SUM(f.upvotes) AS total_upvotes,
    SUM(f.downvotes) AS total_downvotes
FROM fact_customer_voice f
JOIN dim_channel c ON f.channel_key = c.channel_key
GROUP BY c.channel_name, c.channel_group;

CREATE VIEW IF NOT EXISTS vw_kpi_by_topic AS
SELECT
    COALESCE(t.topic_key, -1) AS topic_id,
    COALESCE(t.topic_label, 'Unassigned') AS topic_label,
    COALESCE(t.top_terms, '') AS top_terms,
    COUNT(*) AS voice_volume,
    ROUND(100.0 * SUM(CASE WHEN f.vader_label = 'Negative' THEN 1 ELSE 0 END) / COUNT(*), 2) AS negative_pct,
    ROUND(AVG(f.sentiment_score_5pt), 2) AS avg_sentiment_5pt,
    ROUND(AVG(f.csat_score), 2) AS avg_csat,
    ROUND(100.0 * AVG(f.churned_flag), 2) AS churn_rate_pct,
    ROUND(100.0 * AVG(f.sla_breach_flag), 2) AS sla_breach_pct,
    ROUND(SUM(f.revenue_at_risk_usd), 2) AS revenue_at_risk_usd,
    ROUND(AVG(f.priority_score), 2) AS avg_priority_score
FROM fact_customer_voice f
LEFT JOIN dim_topic t ON f.topic_key = t.topic_key
GROUP BY t.topic_key, t.topic_label, t.top_terms;

CREATE VIEW IF NOT EXISTS vw_kpi_by_segment AS
SELECT
    f.cluster_id,
    f.cluster_persona,
    COUNT(*) AS record_count,
    COUNT(DISTINCT f.customer_key) AS unique_customers,
    ROUND(AVG(cu.monthly_revenue_usd), 2) AS avg_mrr_usd,
    ROUND(AVG(cu.tenure_months), 1) AS avg_tenure_months,
    ROUND(AVG(f.csat_score), 2) AS avg_csat,
    ROUND(AVG(f.sentiment_score_5pt), 2) AS avg_sentiment_5pt,
    ROUND(100.0 * AVG(f.churned_flag), 2) AS churn_rate_pct,
    ROUND(SUM(f.revenue_at_risk_usd), 2) AS revenue_at_risk_usd
FROM fact_customer_voice f
JOIN dim_customer cu ON f.customer_key = cu.customer_key
GROUP BY f.cluster_id, f.cluster_persona;
