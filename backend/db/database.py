"""
SQLite database — схема под Kaggle Fraud Detection Dataset
"""
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "antifraud.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id                          INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id              TEXT UNIQUE NOT NULL,
    user_id                     TEXT NOT NULL,
    transaction_amount          REAL NOT NULL,
    transaction_type            TEXT,
    timestamp                   TEXT NOT NULL,
    account_balance             REAL,
    device_type                 TEXT,
    location                    TEXT,
    merchant_category           TEXT,
    ip_address_flag             INTEGER DEFAULT 0,
    previous_fraudulent_activity INTEGER DEFAULT 0,
    daily_transaction_count     INTEGER,
    avg_transaction_amount_7d   REAL,
    failed_transaction_count_7d INTEGER,
    card_type                   TEXT,
    card_age                    INTEGER,
    transaction_distance        REAL,
    authentication_method       TEXT,
    risk_score                  REAL,
    is_weekend                  INTEGER DEFAULT 0,
    fraud_label                 INTEGER DEFAULT 0,
    ml_fraud_score              REAL,
    loaded_at                   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT UNIQUE NOT NULL,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS etl_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    filename        TEXT NOT NULL,
    total_rows      INTEGER,
    valid_rows      INTEGER,
    invalid_rows    INTEGER,
    fraud_detected  INTEGER,
    status          TEXT,
    error_message   TEXT,
    started_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at     TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ml_models (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    version         TEXT NOT NULL,
    algorithm       TEXT,
    roc_auc         REAL,
    f1_score        REAL,
    precision_score REAL,
    recall_score    REAL,
    n_train         INTEGER,
    features        TEXT,
    is_active       INTEGER DEFAULT 0,
    trained_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_tx_user      ON transactions(user_id);
CREATE INDEX IF NOT EXISTS idx_tx_fraud     ON transactions(fraud_label);
CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp);
CREATE INDEX IF NOT EXISTS idx_tx_location  ON transactions(location);
CREATE INDEX IF NOT EXISTS idx_tx_type      ON transactions(transaction_type);
CREATE INDEX IF NOT EXISTS idx_tx_category  ON transactions(merchant_category);
"""

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    print(f"✅ Database initialized: {DB_PATH}")

if __name__ == "__main__":
    init_db()