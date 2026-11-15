"""FastAPI serving endpoint extended for SIS-3 with MLflow registry metadata."""
import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
SUMMARY_PATH = ROOT / "mlflow_summary.json"

app = FastAPI(title="QALQAN Guard MLflow + FastAPI Service (SIS-3)", version="2.0.0")
_ARTIFACT = None


def get_artifact() -> dict:
    global _ARTIFACT
    if _ARTIFACT is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail="Run train_mlflow.py first to create model.joblib.")
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT


class TransactionFeatures(BaseModel):
    amount_kzt: float = Field(..., gt=0, example=245000.0)
    velocity_1h: int = Field(..., ge=0, example=5)
    failed_auth_24h: int = Field(..., ge=0, example=3)
    device_trust_score: float = Field(..., ge=0.0, le=1.0, example=0.22)
    account_age_days: int = Field(..., ge=0, example=14)
    is_foreign_ip: int = Field(..., ge=0, le=1, example=1)
    is_night_tx: int = Field(..., ge=0, le=1, example=1)
    merchant_risk_index: float = Field(..., ge=0.0, le=1.0, example=0.81)


@app.get("/")
def root():
    return {"message": "ML API is running", "service": "SIS-3 FastAPI + MLflow"}


@app.get("/model-info")
def model_info():
    art = get_artifact()
    registry = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
    return {
        "model_name": art.get("model_name"),
        "registry_version": art.get("registry_version"),
        "run_id": art.get("run_id"),
        "metrics": art.get("metrics"),
        "runs": registry.get("runs", []),
    }


@app.post("/predict")
def predict(payload: TransactionFeatures):
    art = get_artifact()
    row = pd.DataFrame([payload.model_dump()], columns=art["feature_names"])
    pred_class = int(art["model"].predict(row)[0])
    prob = round(float(art["model"].predict_proba(row)[0][1]), 4)
    tier = "HIGH" if prob >= 0.7 else ("MEDIUM" if prob >= 0.35 else "LOW")
    return {
        "prediction": pred_class,
        "label": "Fraud Risk" if pred_class == 1 else "Legitimate",
        "fraud_probability": prob,
        "risk_tier": tier,
        "model_version": f"{art.get('model_name')} v{art.get('registry_version')}",
    }
