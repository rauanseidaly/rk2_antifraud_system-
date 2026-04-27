"""
Unit tests — ML Pipeline
"""
import os
import sys
import json
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from ml.model import (
    FraudMLPipeline, engineer_features,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES, TARGET
)


# ── Fixtures ──────────────────────────────────────────────────
@pytest.fixture
def trained_ml(tmp_db_with_data):
    """Trained ML pipeline on small in-memory DB."""
    ml = FraudMLPipeline.__new__(FraudMLPipeline)
    ml.pipeline = None
    ml.meta = {}
    ml.train(tmp_db_with_data)
    return ml


@pytest.fixture
def sample_features():
    return {
        "transaction_amount": 150.0,
        "transaction_type": "Online",
        "account_balance": 5000.0,
        "device_type": "Mobile",
        "location": "New York",
        "merchant_category": "Groceries",
        "ip_address_flag": 0,
        "previous_fraudulent_activity": 0,
        "daily_transaction_count": 5,
        "avg_transaction_amount_7d": 100.0,
        "failed_transaction_count_7d": 0,
        "card_type": "Visa",
        "card_age": 60,
        "transaction_distance": 300.0,
        "authentication_method": "OTP",
        "risk_score": 0.4,
        "is_weekend": 0,
        "timestamp": "2024-06-15 14:30:00",
    }


@pytest.fixture
def fraud_features():
    return {
        "transaction_amount": 950.0,
        "transaction_type": "Online",
        "account_balance": 600.0,
        "device_type": "Laptop",
        "location": "Mumbai",
        "merchant_category": "Electronics",
        "ip_address_flag": 1,
        "previous_fraudulent_activity": 1,
        "daily_transaction_count": 19,
        "avg_transaction_amount_7d": 40.0,
        "failed_transaction_count_7d": 6,
        "card_type": "Amex",
        "card_age": 4,
        "transaction_distance": 4700.0,
        "authentication_method": "Password",
        "risk_score": 0.92,
        "is_weekend": 1,
        "timestamp": "2024-06-15 02:15:00",
    }


# ── Feature Engineering ───────────────────────────────────────
class TestFeatureEngineering:
    def test_engineer_features_adds_hour(self):
        df = pd.DataFrame([{"timestamp": "2024-06-15 14:30:00",
                             "transaction_amount": 100.0,
                             "avg_transaction_amount_7d": 80.0,
                             "account_balance": 5000.0}])
        result = engineer_features(df)
        assert "hour" in result.columns
        assert result["hour"].iloc[0] == 14

    def test_engineer_features_adds_day_of_week(self):
        df = pd.DataFrame([{"timestamp": "2024-06-17 10:00:00",  # Monday
                             "transaction_amount": 100.0,
                             "avg_transaction_amount_7d": 80.0,
                             "account_balance": 5000.0}])
        result = engineer_features(df)
        assert "day_of_week" in result.columns
        assert result["day_of_week"].iloc[0] == 0  # Monday = 0

    def test_amount_to_avg_ratio(self):
        df = pd.DataFrame([{"timestamp": "2024-06-15 10:00:00",
                             "transaction_amount": 200.0,
                             "avg_transaction_amount_7d": 100.0,
                             "account_balance": 5000.0}])
        result = engineer_features(df)
        assert "amount_to_avg_ratio" in result.columns
        assert abs(result["amount_to_avg_ratio"].iloc[0] - 2.0) < 0.01

    def test_amount_to_balance_ratio(self):
        df = pd.DataFrame([{"timestamp": "2024-06-15 10:00:00",
                             "transaction_amount": 500.0,
                             "avg_transaction_amount_7d": 100.0,
                             "account_balance": 1000.0}])
        result = engineer_features(df)
        assert "amount_to_balance_ratio" in result.columns
        assert abs(result["amount_to_balance_ratio"].iloc[0] - 0.5) < 0.01

    def test_zero_avg_handled(self):
        """Division by zero in avg should not raise."""
        df = pd.DataFrame([{"timestamp": "2024-06-15 10:00:00",
                             "transaction_amount": 100.0,
                             "avg_transaction_amount_7d": 0.0,
                             "account_balance": 5000.0}])
        result = engineer_features(df)
        assert not result["amount_to_avg_ratio"].isna().any()

    def test_zero_balance_handled(self):
        """Division by zero in balance should not raise."""
        df = pd.DataFrame([{"timestamp": "2024-06-15 10:00:00",
                             "transaction_amount": 100.0,
                             "avg_transaction_amount_7d": 80.0,
                             "account_balance": 0.0}])
        result = engineer_features(df)
        assert not result["amount_to_balance_ratio"].isna().any()

    def test_invalid_timestamp_fallback(self):
        """Bad timestamp should not crash, hour defaults to 12."""
        df = pd.DataFrame([{"timestamp": "not-a-date",
                             "transaction_amount": 100.0,
                             "avg_transaction_amount_7d": 80.0,
                             "account_balance": 5000.0}])
        result = engineer_features(df)
        assert result["hour"].iloc[0] == 12


# ── Feature Config ────────────────────────────────────────────
class TestFeatureConfig:
    def test_risk_score_not_in_features(self):
        """risk_score must NOT be in features (data leakage prevention)."""
        assert "risk_score" not in ALL_FEATURES
        assert "risk_score" not in NUMERIC_FEATURES

    def test_all_features_complete(self):
        assert ALL_FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES

    def test_required_categoricals_present(self):
        required = ["transaction_type", "device_type", "location",
                    "merchant_category", "card_type", "authentication_method"]
        for f in required:
            assert f in CATEGORICAL_FEATURES

    def test_engineered_features_present(self):
        for f in ["hour", "day_of_week", "amount_to_avg_ratio", "amount_to_balance_ratio"]:
            assert f in NUMERIC_FEATURES


# ── Training ──────────────────────────────────────────────────
class TestTraining:
    def test_train_returns_metrics(self, tmp_db_with_data):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        result = ml.train(tmp_db_with_data)
        assert "roc_auc" in result
        assert "f1" in result
        assert "precision" in result
        assert "recall" in result

    def test_train_metrics_in_range(self, tmp_db_with_data):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        result = ml.train(tmp_db_with_data)
        for key in ["roc_auc", "f1", "precision", "recall"]:
            assert 0.0 <= result[key] <= 1.0, f"{key} out of range"

    def test_train_sets_version(self, tmp_db_with_data):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        result = ml.train(tmp_db_with_data)
        assert "version" in result
        assert len(result["version"]) == 15  # YYYYMMDD_HHMMSS

    def test_train_sets_pipeline(self, tmp_db_with_data):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        ml.train(tmp_db_with_data)
        assert ml.pipeline is not None
        assert ml.is_ready()

    def test_train_saves_to_db(self, tmp_db_with_data):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        ml.train(tmp_db_with_data)
        row = tmp_db_with_data.execute(
            "SELECT * FROM ml_models WHERE is_active=1"
        ).fetchone()
        assert row is not None
        assert row["roc_auc"] is not None

    def test_train_insufficient_data_raises(self, tmp_db):
        """Should raise ValueError if fewer than 100 rows."""
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        with pytest.raises(ValueError, match="Not enough data"):
            ml.train(tmp_db)

    def test_retrain_updates_active_model(self, tmp_db_with_data):
        """Each retrain marks only one model as active."""
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        ml.train(tmp_db_with_data)
        ml.train(tmp_db_with_data)
        active_count = tmp_db_with_data.execute(
            "SELECT COUNT(*) FROM ml_models WHERE is_active=1"
        ).fetchone()[0]
        total_count = tmp_db_with_data.execute(
            "SELECT COUNT(*) FROM ml_models"
        ).fetchone()[0]
        assert active_count == 1
        assert total_count == 2  # Two versions saved


# ── Predict ───────────────────────────────────────────────────
class TestPredict:
    def test_predict_returns_required_fields(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        assert "fraud_probability" in result
        assert "fraud_predicted" in result
        assert "risk_level" in result
        assert "model_version" in result

    def test_predict_probability_range(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        assert 0.0 <= result["fraud_probability"] <= 1.0

    def test_predict_label_binary(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        assert result["fraud_predicted"] in [0, 1]

    def test_predict_risk_level_valid(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]

    def test_predict_risk_level_thresholds(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        p = result["fraud_probability"]
        expected = "HIGH" if p >= 0.7 else "MEDIUM" if p >= 0.4 else "LOW"
        assert result["risk_level"] == expected

    def test_predict_without_model_raises(self, sample_features):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        with pytest.raises(RuntimeError, match="No trained model"):
            ml.predict(sample_features)

    def test_predict_missing_fields_handled(self, trained_ml):
        """Partial features dict should not crash."""
        result = trained_ml.predict({"transaction_amount": 100.0})
        assert "fraud_probability" in result

    def test_predict_unknown_category_handled(self, trained_ml, sample_features):
        """Unknown categorical value should not crash (handle_unknown='ignore')."""
        sample_features["transaction_type"] = "UNKNOWN_TYPE_XYZ"
        result = trained_ml.predict(sample_features)
        assert "fraud_probability" in result

    def test_predict_model_version_matches(self, trained_ml, sample_features):
        result = trained_ml.predict(sample_features)
        assert result["model_version"] == trained_ml.meta["version"]


# ── get_info ──────────────────────────────────────────────────
class TestGetInfo:
    def test_get_info_no_model(self):
        ml = FraudMLPipeline.__new__(FraudMLPipeline)
        ml.pipeline = None
        ml.meta = {}
        info = ml.get_info()
        assert info["status"] == "no_model"

    def test_get_info_trained(self, trained_ml):
        info = trained_ml.get_info()
        assert info["status"] == "ready"
        assert "roc_auc" in info
        assert "version" in info
        assert isinstance(info["features"], list)
        assert len(info["features"]) > 0