"""
ETL Pipeline — Kaggle Fraud Detection Transactions Dataset
Columns: Transaction_ID, User_ID, Transaction_Amount, Transaction_Type,
         Timestamp, Account_Balance, Device_Type, Location, Merchant_Category,
         IP_Address_Flag, Previous_Fraudulent_Activity, Daily_Transaction_Count,
         Avg_Transaction_Amount_7d, Failed_Transaction_Count_7d, Card_Type,
         Card_Age, Transaction_Distance, Authentication_Method, Risk_Score,
         Is_Weekend, Fraud_Label
"""
import os
import logging
from datetime import datetime
from typing import Tuple, Dict

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

REQUIRED_COLS = [
    "transaction_id", "user_id", "transaction_amount", "timestamp", "fraud_label"
]

# Canonical column map (lowercase)
COL_MAP = {
    "transaction_id":               "transaction_id",
    "user_id":                      "user_id",
    "transaction_amount":           "transaction_amount",
    "transaction_type":             "transaction_type",
    "timestamp":                    "timestamp",
    "account_balance":              "account_balance",
    "device_type":                  "device_type",
    "location":                     "location",
    "merchant_category":            "merchant_category",
    "ip_address_flag":              "ip_address_flag",
    "previous_fraudulent_activity": "previous_fraudulent_activity",
    "daily_transaction_count":      "daily_transaction_count",
    "avg_transaction_amount_7d":    "avg_transaction_amount_7d",
    "failed_transaction_count_7d":  "failed_transaction_count_7d",
    "card_type":                    "card_type",
    "card_age":                     "card_age",
    "transaction_distance":         "transaction_distance",
    "authentication_method":        "authentication_method",
    "risk_score":                   "risk_score",
    "is_weekend":                   "is_weekend",
    "fraud_label":                  "fraud_label",
}

DB_COLUMNS = list(COL_MAP.values())


class ETLPipeline:
    def extract(self, filepath: str) -> Tuple[pd.DataFrame, Dict]:
        stats = {"total_rows": 0, "extract_errors": []}
        try:
            df = pd.read_csv(filepath, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding="cp1251")
        except Exception as e:
            stats["extract_errors"].append(str(e))
            raise ValueError(f"Read error: {e}")

        stats["total_rows"] = len(df)
        logger.info(f"📥 Extracted {len(df)} rows from {filepath}")
        return df, stats

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        stats = {
            "original_rows": len(df),
            "dropped_duplicates": 0,
            "dropped_nulls": 0,
            "dropped_invalid": 0,
        }

        # 1. Normalize column names
        df.columns = df.columns.str.strip().str.lower()

        # 2. Rename to canonical names
        df = df.rename(columns={c: COL_MAP.get(c, c) for c in df.columns})

        # 3. Check required columns
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # 4. Deduplicate
        before = len(df)
        df = df.drop_duplicates(subset=["transaction_id"])
        stats["dropped_duplicates"] = before - len(df)

        # 5. Drop nulls in required fields
        before = len(df)
        df = df.dropna(subset=["transaction_id", "user_id", "transaction_amount"])
        stats["dropped_nulls"] = before - len(df)

        # 6. Numeric cleaning
        df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
        before = len(df)
        df = df[df["transaction_amount"] > 0]
        stats["dropped_invalid"] += before - len(df)

        for col in ["account_balance", "transaction_distance", "avg_transaction_amount_7d", "risk_score"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in ["ip_address_flag", "previous_fraudulent_activity",
                    "daily_transaction_count", "failed_transaction_count_7d",
                    "card_age", "is_weekend", "fraud_label"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        # 7. Fraud label: clip to 0/1
        df["fraud_label"] = df["fraud_label"].clip(0, 1)

        # 8. Parse timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        before = len(df)
        df = df.dropna(subset=["timestamp"])
        stats["dropped_invalid"] += before - len(df)
        df = df[df["timestamp"] <= pd.Timestamp.now()]
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

        # 9. String cleanup
        for col in ["transaction_type", "device_type", "location",
                    "merchant_category", "card_type", "authentication_method"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().replace("nan", None)

        # 10. Cast IDs to str
        df["transaction_id"] = df["transaction_id"].astype(str)
        df["user_id"] = df["user_id"].astype(str)

        # 11. Keep only DB columns (add missing as None)
        for col in DB_COLUMNS:
            if col not in df.columns:
                df[col] = None

        stats["valid_rows"] = len(df)
        logger.info(f"✅ Transform: {stats['original_rows']} → {stats['valid_rows']} rows")
        return df[DB_COLUMNS], stats

    def load(self, df: pd.DataFrame, db_conn, log_id: int) -> Dict:
        stats = {"inserted": 0, "skipped": 0, "errors": []}
        cursor = db_conn.cursor()

        # Insert users
        for uid in df["user_id"].unique():
            try:
                cursor.execute("INSERT OR IGNORE INTO users (user_id) VALUES (?)", (str(uid),))
            except Exception:
                pass

        insert_sql = f"""
            INSERT OR IGNORE INTO transactions ({', '.join(DB_COLUMNS)})
            VALUES ({', '.join(['?' for _ in DB_COLUMNS])})
        """

        def to_py(val):
            if isinstance(val, float) and np.isnan(val):
                return None
            if hasattr(val, "item"):
                return val.item()
            return val

        for _, row in df.iterrows():
            try:
                values = tuple(to_py(row.get(col)) for col in DB_COLUMNS)
                cursor.execute(insert_sql, values)
                stats["inserted"] += 1
            except Exception as e:
                stats["skipped"] += 1
                if len(stats["errors"]) < 10:
                    stats["errors"].append(str(e))

        db_conn.commit()
        logger.info(f"💾 Loaded: {stats['inserted']} inserted, {stats['skipped']} skipped")
        return stats

    def run(self, filepath: str, db_conn) -> Dict:
        started_at = datetime.now()
        result = {
            "status": "success",
            "filename": os.path.basename(filepath),
            "started_at": started_at.isoformat(),
        }

        cursor = db_conn.cursor()
        cursor.execute(
            "INSERT INTO etl_logs (filename, status, started_at) VALUES (?, 'running', ?)",
            (os.path.basename(filepath), started_at),
        )
        log_id = cursor.lastrowid
        db_conn.commit()

        try:
            df, extract_stats = self.extract(filepath)
            df, transform_stats = self.transform(df)
            load_stats = self.load(df, db_conn, log_id)

            total_rows = extract_stats.get("total_rows", 0)
            valid_rows = transform_stats.get("valid_rows", len(df))
            fraud_count = int(df["fraud_label"].sum()) if "fraud_label" in df.columns else 0

            cursor.execute("""
                UPDATE etl_logs SET
                    total_rows=?, valid_rows=?, invalid_rows=?,
                    fraud_detected=?, status='success', finished_at=?
                WHERE id=?
            """, (total_rows, valid_rows, total_rows - valid_rows, fraud_count, datetime.now(), log_id))
            db_conn.commit()

            result.update({
                "log_id": log_id,
                "total_rows": total_rows,
                "valid_rows": valid_rows,
                "invalid_rows": total_rows - valid_rows,
                "fraud_detected": fraud_count,
                "inserted": load_stats["inserted"],
                "skipped": load_stats["skipped"],
                "finished_at": datetime.now().isoformat(),
            })

        except Exception as e:
            cursor.execute(
                "UPDATE etl_logs SET status='error', error_message=?, finished_at=? WHERE id=?",
                (str(e), datetime.now(), log_id),
            )
            db_conn.commit()
            result["status"] = "error"
            result["error"] = str(e)
            logger.error(f"ETL Error: {e}")

        return result