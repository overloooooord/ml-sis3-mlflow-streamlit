"""Verify MLflow experiment runs, registered model versions, and FastAPI predictions."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from main import app
from train_mlflow import EXPERIMENT_NAME, MODEL_REGISTRY_NAME

ROOT = Path(__file__).resolve().parent.parent


def test_mlflow_tracking_and_registry():
    summary = json.loads((ROOT / "mlflow_summary.json").read_text(encoding="utf-8"))
    assert summary["experiment_name"] == EXPERIMENT_NAME
    assert summary["registered_model"] == MODEL_REGISTRY_NAME
    assert len(summary["runs"]) == 2

    client = MlflowClient(tracking_uri=summary["tracking_uri"])
    versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
    assert len(versions) >= 2


def test_fastapi_model_info_and_predict():
    client = TestClient(app)
    info = client.get("/model-info")
    assert info.status_code == 200
    data = info.json()
    assert data["model_name"] == MODEL_REGISTRY_NAME
    assert len(data["runs"]) == 2

    pred = client.post(
        "/predict",
        json={
            "amount_kzt": 310000.0,
            "velocity_1h": 6,
            "failed_auth_24h": 4,
            "device_trust_score": 0.14,
            "account_age_days": 8,
            "is_foreign_ip": 1,
            "is_night_tx": 1,
            "merchant_risk_index": 0.86,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["prediction"] == 1
    assert "v" in body["model_version"]
