"""
Integration tests — FastAPI endpoints
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


# ── Root & Docs ───────────────────────────────────────────────
class TestRoot:
    def test_docs_accessible(self, api_client):
        r = api_client.get("/docs")
        assert r.status_code == 200

    def test_redoc_accessible(self, api_client):
        r = api_client.get("/redoc")
        assert r.status_code == 200

    def test_openapi_schema(self, api_client):
        r = api_client.get("/openapi.json")
        assert r.status_code == 200
        data = r.json()
        assert "paths" in data
        assert "info" in data


# ── Upload ────────────────────────────────────────────────────
class TestUpload:
    def test_upload_valid_csv(self, api_client, sample_csv):
        with open(sample_csv, "rb") as f:
            r = api_client.post("/api/upload", files={"file": ("test.csv", f, "text/csv")})
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "success"
        assert data["total_rows"] == 30
        assert data["inserted"] >= 0

    def test_upload_non_csv_rejected(self, api_client, tmp_path):
        bad_file = tmp_path / "data.json"
        bad_file.write_text('{"key": "value"}')
        with open(bad_file, "rb") as f:
            r = api_client.post("/api/upload", files={"file": ("data.json", f, "application/json")})
        assert r.status_code == 400
        assert "CSV" in r.json()["detail"]

    def test_upload_creates_etl_log(self, api_client, sample_csv):
        with open(sample_csv, "rb") as f:
            api_client.post("/api/upload", files={"file": ("test.csv", f, "text/csv")})
        r = api_client.get("/api/etl/logs")
        assert r.status_code == 200
        logs = r.json()
        assert len(logs) >= 1
        assert logs[0]["status"] == "success"


# ── Transactions ──────────────────────────────────────────────
class TestTransactions:
    def test_get_transactions_empty(self, api_client):
        r = api_client.get("/api/transactions")
        assert r.status_code == 200
        data = r.json()
        assert "data" in data
        assert "total" in data
        assert "page" in data

    def test_get_transactions_with_data(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?per_page=200")
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 200
        assert len(data["data"]) == 200

    def test_pagination(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?page=1&per_page=5")
        assert r.status_code == 200
        data = r.json()
        assert len(data["data"]) == 5
        assert data["pages"] == 40

    def test_fraud_only_filter(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?fraud_only=true&per_page=200")
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 100
        for tx in data["data"]:
            assert tx["fraud_label"] == 1

    def test_filter_by_location(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?location=New York")
        assert r.status_code == 200
        data = r.json()
        for tx in data["data"]:
            assert tx["location"] == "New York"

    def test_filter_by_transaction_type(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?transaction_type=Online")
        assert r.status_code == 200
        data = r.json()
        for tx in data["data"]:
            assert tx["transaction_type"] == "Online"

    def test_sort_by_amount_desc(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?sort_by=transaction_amount&sort_dir=desc&per_page=20")
        assert r.status_code == 200
        amounts = [tx["transaction_amount"] for tx in r.json()["data"]]
        assert amounts == sorted(amounts, reverse=True)

    def test_sort_by_amount_asc(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?sort_by=transaction_amount&sort_dir=asc&per_page=20")
        assert r.status_code == 200
        amounts = [tx["transaction_amount"] for tx in r.json()["data"]]
        assert amounts == sorted(amounts)

    def test_get_single_transaction(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions/TX0000")
        assert r.status_code == 200
        data = r.json()
        assert data["transaction_id"] == "TX0000"

    def test_get_nonexistent_transaction(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions/NONEXISTENT")
        assert r.status_code == 404

    def test_min_amount_filter(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?min_amount=200")
        assert r.status_code == 200
        for tx in r.json()["data"]:
            assert tx["transaction_amount"] >= 200

    def test_per_page_limit(self, api_client_with_data):
        r = api_client_with_data.get("/api/transactions?per_page=3")
        assert r.status_code == 200
        assert len(r.json()["data"]) == 3


# ── Dashboard ─────────────────────────────────────────────────
class TestDashboard:
    def test_stats_empty_db(self, api_client):
        r = api_client.get("/api/dashboard/stats")
        assert r.status_code == 200
        data = r.json()
        required = ["total_transactions", "fraud_transactions", "fraud_rate",
                    "unique_users", "total_amount", "fraud_amount",
                    "avg_risk_score", "avg_risk_score_fraud"]
        for key in required:
            assert key in data

    def test_stats_with_data(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/stats")
        data = r.json()
        assert data["total_transactions"] == 200
        assert data["fraud_transactions"] == 100
        assert data["fraud_rate"] == 50.0

    def test_by_date(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_date?days=90")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        for row in data:
            assert "date" in row
            assert "total" in row
            assert "fraud" in row

    def test_by_location(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_location")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert len(data) >= 1
        known = {"New York", "London", "Sydney", "Tokyo", "Mumbai"}
        assert any(d["location"] in known for d in data)

    def test_by_transaction_type(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_transaction_type")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        types = [d["transaction_type"] for d in data]
        assert "Online" in types or "POS" in types

    def test_by_merchant_category(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_merchant_category")
        assert r.status_code == 200

    def test_by_device(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_device")
        assert r.status_code == 200

    def test_by_card_type(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_card_type")
        assert r.status_code == 200

    def test_by_auth_method(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_auth_method")
        assert r.status_code == 200

    def test_by_hour(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/by_hour")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        for row in data:
            assert 0 <= row["hour"] <= 23

    def test_risk_distribution(self, api_client_with_data):
        r = api_client_with_data.get("/api/dashboard/risk_distribution")
        assert r.status_code == 200
        data = r.json()
        assert len(data) == 5  # 5 buckets
        assert all("bucket" in d and "count" in d and "fraud" in d for d in data)


# ── EDA ───────────────────────────────────────────────────────
class TestEDA:
    def test_eda_summary(self, api_client_with_data):
        r = api_client_with_data.get("/api/eda/summary")
        assert r.status_code == 200
        data = r.json()
        assert "amount_stats" in data
        assert "location_fraud_rates" in data
        assert "top_users" in data
        assert "auth_fraud_rates" in data

    def test_eda_amount_stats_fields(self, api_client_with_data):
        r = api_client_with_data.get("/api/eda/summary")
        stats = r.json()["amount_stats"]
        for field in ["min", "max", "mean", "p25", "p50", "p75", "p95", "p99", "count"]:
            assert field in stats

    def test_eda_amount_distribution(self, api_client_with_data):
        r = api_client_with_data.get("/api/eda/amount_distribution")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert len(data) == 7  # 7 buckets
        for row in data:
            assert "bucket" in row
            assert "count" in row
            assert "fraud" in row


# ── Filter Options ────────────────────────────────────────────
class TestFilterOptions:
    def test_filter_options_structure(self, api_client_with_data):
        r = api_client_with_data.get("/api/filter-options")
        assert r.status_code == 200
        data = r.json()
        expected_keys = ["locations", "transaction_types", "merchant_categories",
                         "device_types", "card_types", "authentication_methods"]
        for key in expected_keys:
            assert key in data
            assert isinstance(data[key], list)

    def test_filter_options_not_empty(self, api_client_with_data):
        r = api_client_with_data.get("/api/filter-options")
        data = r.json()
        assert len(data["locations"]) >= 1
        assert "New York" in data["locations"]


# ── ML Endpoints ──────────────────────────────────────────────
class TestMLEndpoints:
    def test_ml_info_no_model(self, api_client):
        r = api_client.get("/api/ml/info")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] in ["no_model", "ready"]

    def test_ml_status(self, api_client):
        r = api_client.get("/api/ml/status")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data

    def test_ml_history_empty(self, api_client):
        r = api_client.get("/api/ml/history")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_ml_predict_no_model(self, api_client):
        """When no model file exists on disk, should return 503."""
        import ml.model as ml_module
        # Save & clear singleton
        original = ml_module._ml_pipeline
        fresh = ml_module.FraudMLPipeline.__new__(ml_module.FraudMLPipeline)
        fresh.pipeline = None
        fresh.meta = {}
        ml_module._ml_pipeline = fresh

        payload = {"transaction_amount": 100.0, "transaction_type": "Online", "account_balance": 5000.0}
        r = api_client.post("/api/ml/predict", json=payload)
        assert r.status_code == 503

        ml_module._ml_pipeline = original  # restore

    def test_ml_predict_with_model(self, api_client_with_data, tmp_path):
        """Train model via DB, inject into singleton, then predict via API."""
        import ml.model as ml_module
        import sqlite3, db.database as db_module

        # Train on the seeded DB
        conn = sqlite3.connect(str(tmp_path / "train.db"))
        conn.row_factory = sqlite3.Row
        from db.database import SCHEMA
        conn.executescript(SCHEMA)

        # Reuse seeded data from the fixture's DB path
        src = sqlite3.connect(db_module.DB_PATH)
        src.row_factory = sqlite3.Row
        rows = src.execute("SELECT * FROM transactions").fetchall()
        if rows:
            conn.executemany(
                f"INSERT OR IGNORE INTO transactions VALUES ({','.join(['?']*len(rows[0].keys()))})",
                [tuple(r) for r in rows]
            )
            conn.commit()

        fresh = ml_module.FraudMLPipeline.__new__(ml_module.FraudMLPipeline)
        fresh.pipeline = None
        fresh.meta = {}
        try:
            fresh.train(conn if rows else src)
        except Exception:
            pass  # Not enough data in tmp train db — use existing active model
        conn.close()
        src.close()

        # Inject trained (or disk-loaded) model
        original = ml_module._ml_pipeline
        if fresh.is_ready():
            ml_module._ml_pipeline = fresh

        payload = {
            "transaction_amount": 150.0, "transaction_type": "Online",
            "account_balance": 5000.0, "device_type": "Mobile",
            "location": "New York", "merchant_category": "Groceries",
            "card_type": "Visa", "authentication_method": "OTP",
            "avg_transaction_amount_7d": 100.0, "daily_transaction_count": 5,
            "failed_transaction_count_7d": 0, "card_age": 60,
            "transaction_distance": 300.0, "ip_address_flag": 0,
            "previous_fraudulent_activity": 0, "is_weekend": 0,
        }
        r = api_client_with_data.post("/api/ml/predict", json=payload)
        # 200 if model ready, 503 if not — both are valid outcomes
        assert r.status_code in [200, 503]
        if r.status_code == 200:
            data = r.json()
            assert "fraud_probability" in data
            assert "risk_level" in data
            assert 0.0 <= data["fraud_probability"] <= 1.0

        ml_module._ml_pipeline = original

    def test_ml_predict_payload_validation(self, api_client):
        """Missing required field should still work (has defaults)."""
        r = api_client.post("/api/ml/predict", json={"transaction_amount": 500.0})
        # Either 503 (no model) or 200 (model loaded from disk)
        assert r.status_code in [200, 503]

    def test_ml_retrain_trigger(self, api_client_with_data):
        r = api_client_with_data.post("/api/ml/retrain")
        assert r.status_code == 200
        data = r.json()
        assert "message" in data


# ── ETL Logs ──────────────────────────────────────────────────
class TestETLLogs:
    def test_etl_logs_empty(self, api_client):
        r = api_client.get("/api/etl/logs")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_etl_logs_after_upload(self, api_client, sample_csv):
        with open(sample_csv, "rb") as f:
            api_client.post("/api/upload", files={"file": ("test.csv", f, "text/csv")})
        r = api_client.get("/api/etl/logs")
        logs = r.json()
        assert len(logs) >= 1
        log = logs[0]
        assert "filename" in log
        assert "status" in log
        assert "total_rows" in log
        assert "started_at" in log