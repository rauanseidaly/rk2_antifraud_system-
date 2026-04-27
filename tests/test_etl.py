"""
Unit tests — ETL Pipeline
"""
import pytest
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from etl.pipeline import ETLPipeline, REQUIRED_COLS, DB_COLUMNS


@pytest.fixture
def pipeline():
    return ETLPipeline()


@pytest.fixture
def valid_df():
    """Minimal valid DataFrame matching the Kaggle dataset."""
    return pd.DataFrame([{
        "Transaction_ID": f"TX{i:04d}",
        "User_ID": f"USER{i:03d}",
        "Transaction_Amount": float(50 + i * 20),
        "Transaction_Type": "Online",
        "Timestamp": f"2024-06-{10+i:02d} 14:00:00",
        "Account_Balance": 10000.0,
        "Device_Type": "Mobile",
        "Location": "New York",
        "Merchant_Category": "Groceries",
        "IP_Address_Flag": 0,
        "Previous_Fraudulent_Activity": 0,
        "Daily_Transaction_Count": 5,
        "Avg_Transaction_Amount_7d": 80.0,
        "Failed_Transaction_Count_7d": 0,
        "Card_Type": "Visa",
        "Card_Age": 60,
        "Transaction_Distance": 300.0,
        "Authentication_Method": "OTP",
        "Risk_Score": 0.4,
        "Is_Weekend": 0,
        "Fraud_Label": i % 2,
    } for i in range(10)])


# ── Extract ───────────────────────────────────────────────────
class TestExtract:
    def test_extract_valid_csv(self, pipeline, sample_csv):
        df, stats = pipeline.extract(sample_csv)
        assert len(df) == 30
        assert stats["total_rows"] == 30

    def test_extract_missing_file(self, pipeline):
        with pytest.raises(Exception):
            pipeline.extract("/nonexistent/path/file.csv")

    def test_extract_returns_dataframe(self, pipeline, sample_csv):
        df, _ = pipeline.extract(sample_csv)
        assert isinstance(df, pd.DataFrame)


# ── Transform ─────────────────────────────────────────────────
class TestTransform:
    def test_transform_valid_df(self, pipeline, valid_df):
        df, stats = pipeline.transform(valid_df)
        assert stats["valid_rows"] == 10
        assert stats["dropped_duplicates"] == 0
        assert stats["dropped_nulls"] == 0

    def test_column_normalization(self, pipeline, valid_df):
        """Uppercase column names should be normalized to lowercase."""
        df, _ = pipeline.transform(valid_df)
        for col in df.columns:
            assert col == col.lower(), f"Column {col} not lowercase"

    def test_required_columns_present(self, pipeline, valid_df):
        df, _ = pipeline.transform(valid_df)
        for col in REQUIRED_COLS:
            assert col in df.columns

    def test_output_only_db_columns(self, pipeline, valid_df):
        df, _ = pipeline.transform(valid_df)
        assert list(df.columns) == DB_COLUMNS

    def test_deduplication(self, pipeline, valid_df):
        """Duplicate transaction_ids should be removed."""
        duped = pd.concat([valid_df, valid_df.iloc[:3]], ignore_index=True)
        df, stats = pipeline.transform(duped)
        assert stats["dropped_duplicates"] == 3
        assert df["transaction_id"].nunique() == len(df)

    def test_negative_amounts_dropped(self, pipeline, valid_df):
        valid_df.loc[0, "Transaction_Amount"] = -50.0
        valid_df.loc[1, "Transaction_Amount"] = 0.0
        df, stats = pipeline.transform(valid_df)
        assert all(df["transaction_amount"] > 0)

    def test_fraud_label_clipped_to_01(self, pipeline, valid_df):
        valid_df.loc[0, "Fraud_Label"] = 5
        valid_df.loc[1, "Fraud_Label"] = -1
        df, _ = pipeline.transform(valid_df)
        assert df["fraud_label"].isin([0, 1]).all()

    def test_missing_required_columns_raises(self, pipeline, valid_df):
        df_missing = valid_df.drop(columns=["Transaction_ID"])
        with pytest.raises(ValueError, match="Missing required columns"):
            pipeline.transform(df_missing)

    def test_timestamp_parsed_correctly(self, pipeline, valid_df):
        df, _ = pipeline.transform(valid_df)
        # Should be string in format YYYY-MM-DD HH:MM:SS
        assert df["timestamp"].str.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").all()

    def test_invalid_timestamp_dropped(self, pipeline, valid_df):
        valid_df.loc[0, "Timestamp"] = "not-a-date"
        df, _ = pipeline.transform(valid_df)
        assert "TX0000" not in df["transaction_id"].values

    def test_string_columns_stripped(self, pipeline, valid_df):
        valid_df.loc[0, "Location"] = "  New York  "
        df, _ = pipeline.transform(valid_df)
        assert df.loc[df["transaction_id"] == "TX0000", "location"].values[0] == "New York"

    def test_numeric_coercion(self, pipeline, valid_df):
        """Non-numeric amount is coerced → dropped by amount>0 filter."""
        valid_df = valid_df.copy()
        valid_df["Transaction_Amount"] = valid_df["Transaction_Amount"].astype(object)
        valid_df.loc[0, "Transaction_Amount"] = "abc"
        df, stats = pipeline.transform(valid_df)
        assert (df["transaction_amount"] > 0).all()
        assert len(df) <= len(valid_df)


# ── Load ──────────────────────────────────────────────────────
class TestLoad:
    def test_load_inserts_rows(self, pipeline, valid_df, tmp_db):
        df, _ = pipeline.transform(valid_df)
        stats = pipeline.load(df, tmp_db, log_id=1)
        assert stats["inserted"] == 10
        assert stats["skipped"] == 0

    def test_load_no_duplicates(self, pipeline, valid_df, tmp_db):
        df, _ = pipeline.transform(valid_df)
        stats1 = pipeline.load(df, tmp_db, log_id=1)
        assert stats1["inserted"] == 10
        # Verify uniqueness in DB
        count = tmp_db.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        unique = tmp_db.execute("SELECT COUNT(DISTINCT transaction_id) FROM transactions").fetchone()[0]
        assert count == unique

    def test_load_creates_users(self, pipeline, valid_df, tmp_db):
        df, _ = pipeline.transform(valid_df)
        pipeline.load(df, tmp_db, log_id=1)
        users = tmp_db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        assert users == df["user_id"].nunique()


# ── Full Run ──────────────────────────────────────────────────
class TestFullRun:
    def test_run_success(self, pipeline, sample_csv, tmp_db):
        result = pipeline.run(sample_csv, tmp_db)
        assert result["status"] == "success"
        assert result["total_rows"] == 30
        assert result["inserted"] == 30

    def test_run_creates_etl_log(self, pipeline, sample_csv, tmp_db):
        pipeline.run(sample_csv, tmp_db)
        log = tmp_db.execute("SELECT * FROM etl_logs WHERE status='success'").fetchone()
        assert log is not None
        assert log["filename"] == "test_transactions.csv"

    def test_run_bad_file_returns_error(self, pipeline, tmp_db):
        result = pipeline.run("/nonexistent/file.csv", tmp_db)
        assert result["status"] == "error"
        assert "error" in result

    def test_run_logs_fraud_count(self, pipeline, sample_csv, tmp_db):
        result = pipeline.run(sample_csv, tmp_db)
        assert "fraud_detected" in result
        assert result["fraud_detected"] >= 0