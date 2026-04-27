"""
Shared fixtures for all tests.
"""
import os
import sys
import sqlite3
import tempfile
import pytest

# Make backend importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi.testclient import TestClient


# ── DB fixture ────────────────────────────────────────────────
@pytest.fixture
def tmp_db():
    """In-memory SQLite DB initialized with schema."""
    from db.database import SCHEMA
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def tmp_db_with_data(tmp_db):
    """DB with 200 sample transactions (100 fraud, 100 legit) — enough for ML training."""
    rows = []
    locations  = ["New York", "London", "Sydney", "Tokyo", "Mumbai"]
    tx_types   = ["Online", "POS", "ATM Withdrawal", "Bank Transfer"]
    categories = ["Groceries", "Electronics", "Travel", "Clothing", "Restaurants"]
    cards      = ["Visa", "Mastercard", "Amex", "Discover"]
    auths      = ["OTP", "Biometric", "Password", "PIN"]
    devices    = ["Mobile", "Laptop", "Tablet"]

    for i in range(200):
        is_fraud = i % 2
        rows.append((
            f"TX{i:04d}", f"USER{i % 30:03d}",
            float(50 + (i % 20) * 30),
            tx_types[i % len(tx_types)],
            f"2024-{(i % 12)+1:02d}-{(i % 28)+1:02d} {(i % 24):02d}:00:00",
            float(10000 + (i % 50) * 500),
            devices[i % len(devices)],
            locations[i % len(locations)],
            categories[i % len(categories)],
            i % 2,
            i % 2,
            5 + (i % 10),
            80.0 + (i % 5) * 10,
            i % 5,
            cards[i % len(cards)],
            24 + (i % 100),
            float(100 + (i % 30) * 50),
            auths[i % len(auths)],
            round(0.1 + (i % 9) * 0.1, 1),
            i % 2,
            is_fraud,
            None,
        ))
    tmp_db.executemany("""
        INSERT INTO transactions (
            transaction_id, user_id, transaction_amount, transaction_type,
            timestamp, account_balance, device_type, location, merchant_category,
            ip_address_flag, previous_fraudulent_activity, daily_transaction_count,
            avg_transaction_amount_7d, failed_transaction_count_7d,
            card_type, card_age, transaction_distance,
            authentication_method, risk_score, is_weekend,
            fraud_label, ml_fraud_score
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    tmp_db.execute("INSERT OR IGNORE INTO users (user_id) VALUES ('USER000')")
    tmp_db.commit()
    return tmp_db


@pytest.fixture
def sample_csv(tmp_path):
    """Write a small valid CSV file matching the Kaggle dataset format."""
    content = (
        "Transaction_ID,User_ID,Transaction_Amount,Transaction_Type,Timestamp,"
        "Account_Balance,Device_Type,Location,Merchant_Category,"
        "IP_Address_Flag,Previous_Fraudulent_Activity,Daily_Transaction_Count,"
        "Avg_Transaction_Amount_7d,Failed_Transaction_Count_7d,"
        "Card_Type,Card_Age,Transaction_Distance,Authentication_Method,"
        "Risk_Score,Is_Weekend,Fraud_Label\n"
    )
    for i in range(30):
        content += (
            f"TX{i:04d},USER{i:03d},{50+i*10}.0,Online,"
            f"2024-06-{10+i%20:02d} 12:00:00,"
            f"{5000+i*100}.0,Mobile,New York,Groceries,"
            f"{i%2},{i%2},{3+i},{60+i}.0,{i%3},"
            f"Visa,{24+i},{100+i*10}.0,OTP,{0.3+i*0.01},{i%2},{i%2}\n"
        )
    p = tmp_path / "test_transactions.csv"
    p.write_text(content)
    return str(p)


# ── API fixtures ──────────────────────────────────────────────
@pytest.fixture
def api_client(tmp_path):
    """FastAPI TestClient with isolated file-based SQLite DB."""
    import db.database as db_module
    import main

    db_path = str(tmp_path / "test.db")
    original_path = db_module.DB_PATH
    db_module.DB_PATH = db_path
    db_module.init_db()

    def patched_get_conn():
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    original_get_conn = db_module.get_connection
    db_module.get_connection = patched_get_conn
    main.get_connection = patched_get_conn

    with TestClient(main.app) as client:
        yield client

    db_module.get_connection = original_get_conn
    main.get_connection = original_get_conn
    db_module.DB_PATH = original_path


@pytest.fixture
def api_client_with_data(tmp_path):
    """FastAPI TestClient with file-based SQLite DB pre-populated with 200 rows."""
    import db.database as db_module
    import main
    import sqlite3 as _sqlite3

    db_path = str(tmp_path / "test_data.db")
    original_path = db_module.DB_PATH
    db_module.DB_PATH = db_path
    db_module.init_db()

    # Seed data
    conn = _sqlite3.connect(db_path)
    conn.row_factory = _sqlite3.Row
    locations  = ["New York", "London", "Sydney", "Tokyo", "Mumbai"]
    tx_types   = ["Online", "POS", "ATM Withdrawal", "Bank Transfer"]
    categories = ["Groceries", "Electronics", "Travel", "Clothing", "Restaurants"]
    cards      = ["Visa", "Mastercard", "Amex", "Discover"]
    auths      = ["OTP", "Biometric", "Password", "PIN"]
    devices    = ["Mobile", "Laptop", "Tablet"]
    rows = []
    for i in range(200):
        rows.append((
            f"TX{i:04d}", f"USER{i % 30:03d}",
            float(50 + (i % 20) * 30),
            tx_types[i % len(tx_types)],
            f"2024-{(i % 12)+1:02d}-{(i % 28)+1:02d} {(i % 24):02d}:00:00",
            float(10000 + (i % 50) * 500),
            devices[i % len(devices)],
            locations[i % len(locations)],
            categories[i % len(categories)],
            i % 2, i % 2, 5 + (i % 10),
            80.0 + (i % 5) * 10, i % 5,
            cards[i % len(cards)], 24 + (i % 100),
            float(100 + (i % 30) * 50),
            auths[i % len(auths)],
            round(0.1 + (i % 9) * 0.1, 1), i % 2, i % 2, None,
        ))
    conn.executemany("""
        INSERT INTO transactions (
            transaction_id, user_id, transaction_amount, transaction_type,
            timestamp, account_balance, device_type, location, merchant_category,
            ip_address_flag, previous_fraudulent_activity, daily_transaction_count,
            avg_transaction_amount_7d, failed_transaction_count_7d,
            card_type, card_age, transaction_distance,
            authentication_method, risk_score, is_weekend, fraud_label, ml_fraud_score
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.execute("INSERT OR IGNORE INTO users (user_id) VALUES ('USER000')")
    conn.commit()
    conn.close()

    def patched_get_conn():
        c = _sqlite3.connect(db_path)
        c.row_factory = _sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c

    original_get_conn = db_module.get_connection
    db_module.get_connection = patched_get_conn
    main.get_connection = patched_get_conn

    with TestClient(main.app) as client:
        yield client

    db_module.get_connection = original_get_conn
    main.get_connection = original_get_conn
    db_module.DB_PATH = original_path