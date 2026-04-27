"""
ML Pipeline — Fraud Detection
Features: все 20 колонок датасета + feature engineering
Model: XGBoost / LightGBM с sklearn Pipeline
"""
import os
import json
import logging
import pickle
from datetime import datetime
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)
from sklearn.ensemble import GradientBoostingClassifier

logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

ACTIVE_MODEL_PATH = os.path.join(MODEL_DIR, "active_model.pkl")
ACTIVE_META_PATH  = os.path.join(MODEL_DIR, "active_model_meta.json")

# ── Feature lists ───────────────────────────────────────────────
NUMERIC_FEATURES = [
    "transaction_amount",
    "account_balance",
    "daily_transaction_count",
    "avg_transaction_amount_7d",
    "failed_transaction_count_7d",
    "card_age",
    "transaction_distance",
    "ip_address_flag",
    "previous_fraudulent_activity",
    "is_weekend",
    # engineered
    "amount_to_avg_ratio",
    "amount_to_balance_ratio",
    "hour",
    "day_of_week",
]

CATEGORICAL_FEATURES = [
    "transaction_type",
    "device_type",
    "location",
    "merchant_category",
    "card_type",
    "authentication_method",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "fraud_label"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features."""
    df = df.copy()

    # Time features
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    df["hour"]        = ts.dt.hour.fillna(12).astype(int)
    df["day_of_week"] = ts.dt.dayofweek.fillna(0).astype(int)

    # Ratio features
    avg = df["avg_transaction_amount_7d"].replace(0, np.nan)
    df["amount_to_avg_ratio"] = (df["transaction_amount"] / avg).fillna(1.0).clip(0, 100)

    bal = df["account_balance"].replace(0, np.nan)
    df["amount_to_balance_ratio"] = (df["transaction_amount"] / bal).fillna(0.0).clip(0, 10)

    return df


def build_pipeline() -> Pipeline:
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ], remainder="drop")

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


class FraudMLPipeline:
    def __init__(self):
        self.pipeline: Optional[Pipeline] = None
        self.meta: Dict = {}
        self._load_active()

    def _load_active(self):
        if os.path.exists(ACTIVE_MODEL_PATH):
            try:
                with open(ACTIVE_MODEL_PATH, "rb") as f:
                    self.pipeline = pickle.load(f)
                with open(ACTIVE_META_PATH) as f:
                    self.meta = json.load(f)
                logger.info(f"✅ Loaded model v{self.meta.get('version', '?')}")
            except Exception as e:
                logger.warning(f"Could not load model: {e}")

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def train(self, db_conn) -> Dict:
        """Train on all data from DB, save model, return metrics."""
        logger.info("🚀 Starting training...")

        # Load from DB
        df = pd.read_sql(
            "SELECT * FROM transactions WHERE fraud_label IS NOT NULL",
            db_conn
        )
        if len(df) < 100:
            raise ValueError(f"Not enough data: {len(df)} rows (need ≥ 100)")

        logger.info(f"Loaded {len(df)} rows, fraud rate: {df[TARGET].mean():.2%}")

        # Feature engineering
        df = engineer_features(df)

        # Fill missing categoricals
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)

        # Fill missing numerics
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        X = df[ALL_FEATURES]
        y = df[TARGET].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        # Evaluate
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "roc_auc":   round(float(roc_auc_score(y_test, y_proba)), 4),
            "f1":        round(float(f1_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall":    round(float(recall_score(y_test, y_pred)), 4),
            "conf_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        version = datetime.now().strftime("%Y%m%d_%H%M%S")
        meta = {
            "version":   version,
            "algorithm": "GradientBoosting",
            "n_train":   len(X_train),
            "n_test":    len(X_test),
            "features":  ALL_FEATURES,
            "trained_at": datetime.now().isoformat(),
            **metrics,
        }

        # Save
        versioned_path = os.path.join(MODEL_DIR, f"model_{version}.pkl")
        with open(versioned_path, "wb") as f:
            pickle.dump(pipeline, f)
        with open(ACTIVE_MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)
        with open(ACTIVE_META_PATH, "w") as f:
            json.dump(meta, f, indent=2)

        # Save to DB
        try:
            cursor = db_conn.cursor()
            cursor.execute("UPDATE ml_models SET is_active=0")
            cursor.execute("""
                INSERT INTO ml_models
                (version, algorithm, roc_auc, f1_score, precision_score, recall_score,
                 n_train, features, is_active, trained_at)
                VALUES (?,?,?,?,?,?,?,?,1,?)
            """, (version, "GradientBoosting", metrics["roc_auc"], metrics["f1"],
                  metrics["precision"], metrics["recall"], len(X_train),
                  json.dumps(ALL_FEATURES), datetime.now()))
            db_conn.commit()
        except Exception as e:
            logger.warning(f"Could not save model to DB: {e}")

        self.pipeline = pipeline
        self.meta = meta
        logger.info(f"✅ Model v{version} trained. ROC-AUC={metrics['roc_auc']}")
        return meta

    def predict(self, features: Dict) -> Dict:
        """Predict fraud probability for a single transaction."""
        if not self.is_ready():
            raise RuntimeError("No trained model available. Call /api/ml/retrain first.")

        row = pd.DataFrame([features])
        row = engineer_features(row)

        for col in CATEGORICAL_FEATURES:
            row[col] = row.get(col, pd.Series(["unknown"])).fillna("unknown").astype(str)
        for col in NUMERIC_FEATURES:
            row[col] = pd.to_numeric(row.get(col, pd.Series([0])), errors="coerce").fillna(0)

        # Ensure all columns present
        for col in ALL_FEATURES:
            if col not in row.columns:
                row[col] = 0

        proba = float(self.pipeline.predict_proba(row[ALL_FEATURES])[0, 1])
        pred  = int(proba >= 0.5)

        return {
            "fraud_probability": round(proba, 4),
            "fraud_predicted":   pred,
            "risk_level":        "HIGH" if proba >= 0.7 else "MEDIUM" if proba >= 0.4 else "LOW",
            "model_version":     self.meta.get("version", "unknown"),
        }

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Predict for a DataFrame, return probabilities."""
        if not self.is_ready():
            return np.zeros(len(df))

        df = engineer_features(df)
        for col in CATEGORICAL_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna("unknown").astype(str)
            else:
                df[col] = "unknown"
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            else:
                df[col] = 0

        return self.pipeline.predict_proba(df[ALL_FEATURES])[:, 1]

    def get_info(self) -> Dict:
        if not self.meta:
            return {"status": "no_model", "message": "Model not trained yet"}
        return {
            "status":     "ready",
            "version":    self.meta.get("version"),
            "algorithm":  self.meta.get("algorithm"),
            "roc_auc":    self.meta.get("roc_auc"),
            "f1":         self.meta.get("f1"),
            "precision":  self.meta.get("precision"),
            "recall":     self.meta.get("recall"),
            "n_train":    self.meta.get("n_train"),
            "trained_at": self.meta.get("trained_at"),
            "features":   self.meta.get("features", []),
        }


# Singleton
_ml_pipeline: Optional[FraudMLPipeline] = None

def get_ml_pipeline() -> FraudMLPipeline:
    global _ml_pipeline
    if _ml_pipeline is None:
        _ml_pipeline = FraudMLPipeline()
    return _ml_pipeline