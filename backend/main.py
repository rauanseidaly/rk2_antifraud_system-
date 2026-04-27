"""
FastAPI AntiFraud CRM Backend
Dataset: Kaggle Fraud Detection Transactions Dataset
"""
import os
import sys
import math
import tempfile
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR     = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
INDEX_HTML   = os.path.join(FRONTEND_DIR, "index.html")

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "backend"))

from db.database import get_connection, init_db
from etl.pipeline import ETLPipeline
from ml.model import get_ml_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALLOWED_SORT = {
    "transaction_id", "user_id", "transaction_amount", "transaction_type",
    "timestamp", "account_balance", "device_type", "location",
    "merchant_category", "card_type", "risk_score", "fraud_label",
    "authentication_method", "ip_address_flag", "previous_fraudulent_activity",
}

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    get_ml_pipeline()   # load model if exists
    logger.info("✅ AntiFraud CRM started")
    yield

app = FastAPI(
    title="AntiFraud CRM API",
    description="Fraud Detection System — Kaggle Dataset",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/", include_in_schema=False)
async def root():
    if os.path.exists(INDEX_HTML):
        return FileResponse(INDEX_HTML)
    return {"message": "AntiFraud API v2.0", "docs": "/docs"}


# ── ETL ───────────────────────────────────────────────────────
@app.post("/api/upload", summary="Upload & ETL CSV file")
async def upload_transactions(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode="wb") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        pipeline = ETLPipeline()
        conn = get_connection()
        result = pipeline.run(tmp_path, conn)
        conn.close()
        return result
    except Exception as e:
        raise HTTPException(500, f"ETL error: {str(e)}")
    finally:
        os.unlink(tmp_path)


# ── Transactions ──────────────────────────────────────────────
@app.get("/api/transactions", summary="List transactions with filters & pagination")
async def get_transactions(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=200),
    transaction_id: Optional[str] = None,
    user_id: Optional[str] = None,
    location: Optional[str] = None,
    transaction_type: Optional[str] = None,
    merchant_category: Optional[str] = None,
    device_type: Optional[str] = None,
    card_type: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    fraud_only: bool = False,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    sort_by: Optional[str] = "timestamp",
    sort_dir: Optional[str] = "desc",
):
    if sort_by not in ALLOWED_SORT:
        sort_by = "timestamp"
    sort_dir_sql = "ASC" if sort_dir and sort_dir.lower() == "asc" else "DESC"

    conn = get_connection()
    cursor = conn.cursor()
    where_clauses, params = [], []

    if fraud_only:         where_clauses.append("fraud_label = 1")
    if transaction_id:     where_clauses.append("transaction_id LIKE ?"); params.append(f"%{transaction_id}%")
    if user_id:            where_clauses.append("user_id LIKE ?"); params.append(f"%{user_id}%")
    if location:           where_clauses.append("location = ?"); params.append(location)
    if transaction_type:   where_clauses.append("transaction_type = ?"); params.append(transaction_type)
    if merchant_category:  where_clauses.append("merchant_category = ?"); params.append(merchant_category)
    if device_type:        where_clauses.append("device_type = ?"); params.append(device_type)
    if card_type:          where_clauses.append("card_type = ?"); params.append(card_type)
    if date_from:          where_clauses.append("timestamp >= ?"); params.append(date_from)
    if date_to:            where_clauses.append("timestamp <= ?"); params.append(date_to + " 23:59:59")
    if min_amount:         where_clauses.append("transaction_amount >= ?"); params.append(min_amount)
    if max_amount:         where_clauses.append("transaction_amount <= ?"); params.append(max_amount)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    total = cursor.execute(f"SELECT COUNT(*) FROM transactions {where_sql}", params).fetchone()[0]
    offset = (page - 1) * per_page
    rows = cursor.execute(
        f"SELECT * FROM transactions {where_sql} ORDER BY {sort_by} {sort_dir_sql} LIMIT ? OFFSET ?",
        params + [per_page, offset]
    ).fetchall()
    conn.close()

    return {
        "total": total,
        "page": page,
        "per_page": per_page,
        "pages": math.ceil(total / per_page) if total else 1,
        "data": [dict(r) for r in rows],
    }


@app.get("/api/transactions/{transaction_id}", summary="Get single transaction")
async def get_transaction(transaction_id: str):
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "Transaction not found")
    return dict(row)


# ── Dashboard ─────────────────────────────────────────────────
@app.get("/api/dashboard/stats", summary="Main KPI stats")
async def get_dashboard_stats():
    conn = get_connection()
    c = conn.cursor()
    total        = c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    fraud        = c.execute("SELECT COUNT(*) FROM transactions WHERE fraud_label=1").fetchone()[0]
    total_amount = c.execute("SELECT COALESCE(SUM(transaction_amount),0) FROM transactions").fetchone()[0]
    fraud_amount = c.execute("SELECT COALESCE(SUM(transaction_amount),0) FROM transactions WHERE fraud_label=1").fetchone()[0]
    users        = c.execute("SELECT COUNT(DISTINCT user_id) FROM transactions").fetchone()[0]
    avg_risk     = c.execute("SELECT ROUND(AVG(risk_score),4) FROM transactions").fetchone()[0]
    avg_risk_fraud = c.execute("SELECT ROUND(AVG(risk_score),4) FROM transactions WHERE fraud_label=1").fetchone()[0]
    conn.close()
    return {
        "total_transactions":       total,
        "fraud_transactions":       fraud,
        "legitimate_transactions":  total - fraud,
        "fraud_rate":               round(fraud / total * 100, 2) if total else 0,
        "total_amount":             round(total_amount, 2),
        "fraud_amount":             round(fraud_amount, 2),
        "unique_users":             users,
        "avg_risk_score":           avg_risk or 0,
        "avg_risk_score_fraud":     avg_risk_fraud or 0,
    }


@app.get("/api/dashboard/by_date")
async def get_by_date(days: int = Query(90, ge=7, le=365)):
    conn = get_connection()
    rows = conn.execute(f"""
        SELECT DATE(timestamp) as date,
               COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(SUM(transaction_amount),2) as amount
        FROM transactions
        WHERE timestamp >= datetime('now', '-{days} days')
        GROUP BY DATE(timestamp) ORDER BY date
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_location")
async def get_by_location():
    conn = get_connection()
    rows = conn.execute("""
        SELECT location, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(AVG(transaction_amount),2) as avg_amount,
               ROUND(AVG(risk_score),4) as avg_risk
        FROM transactions WHERE location IS NOT NULL
        GROUP BY location ORDER BY total DESC LIMIT 20
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_transaction_type")
async def get_by_transaction_type():
    conn = get_connection()
    rows = conn.execute("""
        SELECT transaction_type, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(SUM(transaction_amount),2) as total_amount,
               ROUND(AVG(transaction_amount),2) as avg_amount
        FROM transactions GROUP BY transaction_type ORDER BY total DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_merchant_category")
async def get_by_merchant_category():
    conn = get_connection()
    rows = conn.execute("""
        SELECT merchant_category, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(SUM(transaction_amount),2) as total_amount
        FROM transactions GROUP BY merchant_category ORDER BY total DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_device")
async def get_by_device():
    conn = get_connection()
    rows = conn.execute("""
        SELECT device_type, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(AVG(risk_score),4) as avg_risk
        FROM transactions WHERE device_type IS NOT NULL
        GROUP BY device_type ORDER BY total DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_card_type")
async def get_by_card_type():
    conn = get_connection()
    rows = conn.execute("""
        SELECT card_type, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud,
               ROUND(AVG(transaction_amount),2) as avg_amount
        FROM transactions WHERE card_type IS NOT NULL
        GROUP BY card_type ORDER BY total DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_auth_method")
async def get_by_auth_method():
    conn = get_connection()
    rows = conn.execute("""
        SELECT authentication_method, COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud
        FROM transactions WHERE authentication_method IS NOT NULL
        GROUP BY authentication_method ORDER BY total DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/by_hour")
async def get_by_hour():
    conn = get_connection()
    rows = conn.execute("""
        SELECT CAST(strftime('%H', timestamp) AS INTEGER) as hour,
               COUNT(*) as total,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud
        FROM transactions GROUP BY hour ORDER BY hour
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.get("/api/dashboard/risk_distribution")
async def get_risk_distribution():
    conn = get_connection()
    buckets = [
        (0.0, 0.2, "0.0–0.2"), (0.2, 0.4, "0.2–0.4"),
        (0.4, 0.6, "0.4–0.6"), (0.6, 0.8, "0.6–0.8"),
        (0.8, 1.01, "0.8–1.0"),
    ]
    result = []
    for lo, hi, label in buckets:
        row = conn.execute("""
            SELECT COUNT(*) as count,
                   SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud
            FROM transactions WHERE risk_score >= ? AND risk_score < ?
        """, (lo, hi)).fetchone()
        result.append({"bucket": label, "count": row["count"], "fraud": row["fraud"]})
    conn.close()
    return result


# ── EDA ───────────────────────────────────────────────────────
@app.get("/api/eda/summary")
async def get_eda_summary():
    conn = get_connection()
    c = conn.cursor()

    amt = c.execute("""
        SELECT ROUND(MIN(transaction_amount),2) as min,
               ROUND(MAX(transaction_amount),2) as max,
               ROUND(AVG(transaction_amount),2) as mean,
               COUNT(*) as count
        FROM transactions
    """).fetchone()

    amounts = [r[0] for r in c.execute(
        "SELECT transaction_amount FROM transactions ORDER BY transaction_amount"
    ).fetchall()]

    def pct(data, p):
        if not data: return 0
        return round(data[min(int(len(data) * p / 100), len(data)-1)], 2)

    loc_fraud = c.execute("""
        SELECT location,
               ROUND(AVG(CAST(fraud_label AS FLOAT)) * 100, 2) as fraud_rate,
               ROUND(AVG(transaction_amount),2) as avg_amount,
               COUNT(*) as total
        FROM transactions GROUP BY location ORDER BY fraud_rate DESC
    """).fetchall()

    top_users = c.execute("""
        SELECT user_id, COUNT(*) as tx_count,
               SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud_count,
               ROUND(SUM(transaction_amount),2) as total_amount,
               ROUND(AVG(risk_score),4) as avg_risk
        FROM transactions GROUP BY user_id ORDER BY tx_count DESC LIMIT 10
    """).fetchall()

    auth_stats = c.execute("""
        SELECT authentication_method,
               ROUND(AVG(CAST(fraud_label AS FLOAT))*100,2) as fraud_rate,
               COUNT(*) as total
        FROM transactions GROUP BY authentication_method ORDER BY fraud_rate DESC
    """).fetchall()

    conn.close()
    return {
        "amount_stats": {
            "min": amt["min"], "max": amt["max"],
            "mean": amt["mean"], "count": amt["count"],
            "p25": pct(amounts, 25), "p50": pct(amounts, 50),
            "p75": pct(amounts, 75), "p95": pct(amounts, 95), "p99": pct(amounts, 99),
        },
        "location_fraud_rates": [dict(r) for r in loc_fraud],
        "top_users":            [dict(r) for r in top_users],
        "auth_fraud_rates":     [dict(r) for r in auth_stats],
    }


@app.get("/api/eda/amount_distribution")
async def get_amount_distribution():
    conn = get_connection()
    buckets = [
        (0, 50, "0–50"), (50, 100, "50–100"), (100, 200, "100–200"),
        (200, 400, "200–400"), (400, 700, "400–700"), (700, 1200, "700–1200"), (1200, 99999, ">1200"),
    ]
    result = []
    for lo, hi, label in buckets:
        row = conn.execute("""
            SELECT COUNT(*) as count, SUM(CASE WHEN fraud_label=1 THEN 1 ELSE 0 END) as fraud
            FROM transactions WHERE transaction_amount >= ? AND transaction_amount < ?
        """, (lo, hi)).fetchone()
        result.append({"bucket": label, "count": row["count"], "fraud": row["fraud"]})
    conn.close()
    return result


# ── Misc ─────────────────────────────────────────────────────
@app.get("/api/filter-options", summary="Get all distinct values for filters")
async def get_filter_options():
    conn = get_connection()
    c = conn.cursor()
    def distinct(col):
        rows = c.execute(
            f"SELECT DISTINCT {col} FROM transactions WHERE {col} IS NOT NULL ORDER BY {col}"
        ).fetchall()
        return [r[0] for r in rows if r[0] and r[0] != "None"]
    result = {
        "locations":            distinct("location"),
        "transaction_types":    distinct("transaction_type"),
        "merchant_categories":  distinct("merchant_category"),
        "device_types":         distinct("device_type"),
        "card_types":           distinct("card_type"),
        "authentication_methods": distinct("authentication_method"),
    }
    conn.close()
    return result


@app.get("/api/etl/logs", summary="ETL run history")
async def get_etl_logs():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM etl_logs ORDER BY started_at DESC LIMIT 20").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── ML ────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    transaction_amount:           float
    transaction_type:             str = "Online"
    account_balance:              float = 50000.0
    device_type:                  str = "Mobile"
    location:                     str = "New York"
    merchant_category:            str = "Groceries"
    ip_address_flag:              int = 0
    previous_fraudulent_activity: int = 0
    daily_transaction_count:      int = 5
    avg_transaction_amount_7d:    float = 100.0
    failed_transaction_count_7d:  int = 0
    card_type:                    str = "Visa"
    card_age:                     int = 60
    transaction_distance:         float = 500.0
    authentication_method:        str = "OTP"
    risk_score:                   float = 0.5
    is_weekend:                   int = 0
    timestamp:                    str = ""


@app.post("/api/ml/predict", summary="Predict fraud probability for a transaction")
async def ml_predict(req: PredictRequest):
    ml = get_ml_pipeline()
    if not ml.is_ready():
        raise HTTPException(503, "Model not trained yet. Call POST /api/ml/retrain first.")
    try:
        features = req.model_dump()
        if not features["timestamp"]:
            features["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return ml.predict(features)
    except Exception as e:
        raise HTTPException(500, str(e))


_training_status = {"status": "idle", "started_at": None, "result": None}

def _train_background(db_conn_factory):
    global _training_status
    _training_status = {"status": "running", "started_at": datetime.now().isoformat(), "result": None}
    try:
        conn = db_conn_factory()
        ml = get_ml_pipeline()
        result = ml.train(conn)
        conn.close()
        _training_status = {"status": "done", "started_at": _training_status["started_at"], "result": result}
    except Exception as e:
        _training_status = {"status": "error", "started_at": _training_status["started_at"], "result": {"error": str(e)}}


@app.post("/api/ml/retrain", summary="Trigger model retraining on all DB data")
async def ml_retrain(background_tasks: BackgroundTasks):
    global _training_status
    if _training_status["status"] == "running":
        return {"message": "Training already in progress", **_training_status}
    background_tasks.add_task(_train_background, get_connection)
    return {"message": "Training started in background. Poll /api/ml/status for progress."}


@app.get("/api/ml/status", summary="Current training job status")
async def ml_status():
    return _training_status


@app.get("/api/ml/info", summary="Active model info & metrics")
async def ml_info():
    return get_ml_pipeline().get_info()


@app.get("/api/ml/history", summary="All trained model versions from DB")
async def ml_history():
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM ml_models ORDER BY trained_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)