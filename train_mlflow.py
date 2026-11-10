"""SIS-3: MLflow Experiment Tracking & Model Registry for QALQAN Guard."""
import json
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "amount_kzt",
    "velocity_1h",
    "failed_auth_24h",
    "device_trust_score",
    "account_age_days",
    "is_foreign_ip",
    "is_night_tx",
    "merchant_risk_index",
]

MODEL_REGISTRY_NAME = "QALQAN_Guard_Fraud_Detector"
EXPERIMENT_NAME = "QALQAN_Guard_Fraud_Detection"


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount_kzt = np.round(rng.lognormal(mean=9.4, sigma=1.15, size=n_samples), 2)
    velocity_1h = rng.poisson(lam=1.6, size=n_samples)
    failed_auth_24h = rng.poisson(lam=0.45, size=n_samples)
    device_trust_score = np.round(rng.beta(a=5.0, b=1.8, size=n_samples), 4)
    account_age_days = rng.integers(1, 1800, size=n_samples)
    is_foreign_ip = rng.binomial(1, 0.14, size=n_samples)
    is_night_tx = rng.binomial(1, 0.18, size=n_samples)
    merchant_risk_index = np.round(rng.beta(a=2.0, b=5.0, size=n_samples), 4)

    logit = (
        -2.20
        + 0.85 * np.log1p(amount_kzt / 25000.0)
        + 0.55 * np.maximum(velocity_1h - 1, 0)
        + 0.95 * failed_auth_24h
        - 2.20 * device_trust_score
        - 0.50 * np.log1p(account_age_days / 180.0)
        + 1.65 * is_foreign_ip
        + 1.05 * is_night_tx
        + 2.80 * merchant_risk_index
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    is_fraud = ((1.0 / (1.0 + np.exp(-logit))) >= 0.5).astype(int)
    return pd.DataFrame({
        "amount_kzt": amount_kzt,
        "velocity_1h": velocity_1h,
        "failed_auth_24h": failed_auth_24h,
        "device_trust_score": device_trust_score,
        "account_age_days": account_age_days,
        "is_foreign_ip": is_foreign_ip,
        "is_night_tx": is_night_tx,
        "merchant_risk_index": merchant_risk_index,
        "is_fraud": is_fraud,
    })


def run_experiments(base_dir: Path | None = None) -> dict:
    root = base_dir or Path(__file__).resolve().parent
    db_path = root / "mlflow.db"
    artifacts_dir = root / "mlartifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)

    df = generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_NAMES], df["is_fraud"], test_size=0.2, random_state=42, stratify=df["is_fraud"]
    )

    runs_summary = []

    candidates = [
        (
            "LogReg_Baseline",
            {"model_type": "LogisticRegression", "C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42))]),
        ),
        (
            "RandomForest_Champion",
            {"model_type": "RandomForestClassifier", "n_estimators": 150, "max_depth": 10, "class_weight": "balanced", "random_state": 42},
            RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42),
        ),
    ]

    best_artifact = None
    best_f1 = -1.0

    for run_name, params, estimator in candidates:
        with mlflow.start_run(run_name=run_name) as run:
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_test)
            y_prob = estimator.predict_proba(X_test)[:, 1]
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            tmp_model_path = root / "model.joblib"
            artifact_payload = {
                "model": estimator,
                "feature_names": FEATURE_NAMES,
                "metrics": metrics,
                "model_name": MODEL_REGISTRY_NAME,
                "run_id": run.info.run_id,
            }
            joblib.dump(artifact_payload, tmp_model_path)
            mlflow.log_artifact(str(tmp_model_path), artifact_path="exported_joblib")

            model_info = mlflow.sklearn.log_model(
                sk_model=estimator,
                name="sklearn_model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE,
            )
            reg = mlflow.register_model(model_uri=model_info.model_uri, name=MODEL_REGISTRY_NAME)
            client.update_model_version(
                name=MODEL_REGISTRY_NAME,
                version=reg.version,
                description=f"{run_name}: F1={metrics['f1_score']}, ROC-AUC={metrics['roc_auc']}",
            )
            runs_summary.append({
                "run_name": run_name,
                "run_id": run.info.run_id,
                "registry_name": MODEL_REGISTRY_NAME,
                "registry_version": str(reg.version),
                "params": params,
                "metrics": metrics,
            })

            if metrics["f1_score"] >= best_f1:
                best_f1 = metrics["f1_score"]
                best_artifact = {**artifact_payload, "registry_version": str(reg.version)}

    # Keep winning model exported cleanly as model.joblib & tag champion alias
    joblib.dump(best_artifact, root / "model.joblib")
    client.set_registered_model_alias(MODEL_REGISTRY_NAME, "champion", best_artifact["registry_version"])

    summary = {
        "tracking_uri": tracking_uri,
        "experiment_name": EXPERIMENT_NAME,
        "registered_model": MODEL_REGISTRY_NAME,
        "champion_version": best_artifact["registry_version"],
        "runs": runs_summary,
    }
    (root / "mlflow_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_experiments()
