-- Simple Star Schema for Customer Voice Intelligence Warehouse

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_customer (
    customer_id TEXT PRIMARY KEY,
    customer_tier TEXT NOT NULL,
    region TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_revenue_usd REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_channel (
    channel_id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS dim_topic (
    topic_id INTEGER PRIMARY KEY,
    topic_label TEXT NOT NULL,
    top_terms TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_feedback (
    record_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    channel_id INTEGER NOT NULL,
    topic_id INTEGER,
    timestamp TEXT NOT NULL,
    product_area TEXT NOT NULL,
    cleaned_feedback TEXT NOT NULL,
    csat_score REAL NOT NULL,
    resolution_hours REAL NOT NULL,
    sla_breach INTEGER NOT NULL,
    churned_flag INTEGER NOT NULL,
    upvotes INTEGER NOT NULL,
    downvotes INTEGER NOT NULL,
    net_votes INTEGER NOT NULL,
    vader_score_5pt REAL NOT NULL,
    sentiment_label TEXT NOT NULL,
    ml_sentiment_label TEXT NOT NULL,
    cluster_id INTEGER,
    segment_name TEXT,
    revenue_at_risk_usd REAL NOT NULL,
    priority_score REAL NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES dim_customer(customer_id),
    FOREIGN KEY (channel_id) REFERENCES dim_channel(channel_id),
    FOREIGN KEY (topic_id) REFERENCES dim_topic(topic_id)
);
