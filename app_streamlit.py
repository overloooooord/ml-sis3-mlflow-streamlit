"""SIS-3: Streamlit interactive UI for QALQAN Guard Fraud Risk & MLflow Registry."""
import json
import os
from pathlib import Path
import httpx
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
API_URL = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="QALQAN Guard - Fraud Detection UI (SIS-3)", layout="wide")
st.title("QALQAN Guard: ML Fraud Risk Predictor and MLflow Registry UI")
st.caption("Author: Yeraly Abutalifuly (24B030973) | FastAPI + Docker + Streamlit + MLflow")

col_left, col_right = st.columns([1.15, 1])

with col_left:
    st.subheader("1. Transaction Input Features")
    amount_kzt = st.number_input("Amount (KZT)", min_value=1.0, value=320000.0, step=5000.0)
    velocity_1h = st.slider("Transactions in Past 1h (velocity_1h)", 0, 20, 6)
    failed_auth_24h = st.slider("Failed Auth Attempts in 24h", 0, 15, 4)
    device_trust_score = st.slider("Device Trust Score [0..1]", 0.0, 1.0, 0.15, 0.01)
    account_age_days = st.number_input("Account Age (days)", min_value=1, value=12, step=1)
    is_foreign_ip = st.selectbox("Foreign IP Detected?", [0, 1], index=1)
    is_night_tx = st.selectbox("Night Window (00:00–06:00)?", [0, 1], index=1)
    merchant_risk_index = st.slider("Merchant Risk Index [0..1]", 0.0, 1.0, 0.85, 0.01)

    payload = {
        "amount_kzt": float(amount_kzt),
        "velocity_1h": int(velocity_1h),
        "failed_auth_24h": int(failed_auth_24h),
        "device_trust_score": float(device_trust_score),
        "account_age_days": int(account_age_days),
        "is_foreign_ip": int(is_foreign_ip),
        "is_night_tx": int(is_night_tx),
        "merchant_risk_index": float(merchant_risk_index),
    }

    if st.button("Run Fraud Risk Prediction", type="primary", use_container_width=True):
        result = None
        source = "FastAPI Endpoint"
        try:
            resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=3.0)
            if resp.status_code == 200:
                result = resp.json()
        except Exception:
            art = joblib.load(ROOT / "model.joblib")
            row = pd.DataFrame([payload], columns=art["feature_names"])
            pred = int(art["model"].predict(row)[0])
            prob = round(float(art["model"].predict_proba(row)[0][1]), 4)
            result = {
                "prediction": pred,
                "label": "Fraud Risk" if pred == 1 else "Legitimate",
                "fraud_probability": prob,
                "risk_tier": "HIGH" if prob >= 0.7 else ("MEDIUM" if prob >= 0.35 else "LOW"),
                "model_version": f"{art.get('model_name')} v{art.get('registry_version')}",
            }
            source = "Local model.joblib fallback"

        if result:
            st.success(f"Prediction via {source}: **{result['label']}** (`tier={result['risk_tier']}`, `P(fraud)={result['fraud_probability']}`)")
            st.json(result)

with col_right:
    st.subheader("2. MLflow Experiment Tracking & Model Registry")
    summary_path = ROOT / "mlflow_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        st.write(f"**Experiment:** `{summary['experiment_name']}`")
        st.write(f"**Registered Model:** `{summary['registered_model']}` (Champion: **v{summary['champion_version']}**)")
        rows = [
            {
                "Run": r["run_name"],
                "Version": f"v{r['registry_version']}",
                "Accuracy": r["metrics"]["accuracy"],
                "F1-Score": r["metrics"]["f1_score"],
                "ROC-AUC": r["metrics"]["roc_auc"],
            }
            for r in summary["runs"]
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning("Run `python train_mlflow.py` to populate MLflow tracking & registry records.")
