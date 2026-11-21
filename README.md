# QALQAN Guard - Streamlit Frontend & MLflow Tracking/Registry (SIS-3)

Author: **Yeraly Abutalifuly** (`24B030973`, `e_abutalifuly@kbtu.kz`)

Continuation of Practical Task 6 adding:
1. **MLflow Experiment Tracking** (`train_mlflow.py`): logs hyperparameters, accuracy/precision/recall/F1/ROC-AUC, and `model.joblib` artifacts across `LogisticRegression` and `RandomForestClassifier` runs.
2. **MLflow Model Registry**: registers versions of `QALQAN_Guard_Fraud_Detector` in SQLite registry backend (`mlflow.db`) with `champion` alias assignment.
3. **Streamlit Frontend** (`app_streamlit.py`): interactive analyst UI calling FastAPI `/predict` (with local fallback) and rendering experiment/registry metrics.
4. **Full Stack Orchestration** (`Dockerfile` + `docker-compose.yml`) + automated verification (`pytest`).

## Quick Start
```bash
pip install -r requirements.txt
python train_mlflow.py
uvicorn main:app --host 0.0.0.0 --port 8000 &
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 &
streamlit run app_streamlit.py --server.port 8501
```
