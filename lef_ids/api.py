"""Detection API (FastAPI). Run: uvicorn lef_ids.api:app --port 8000
Endpoints: GET /health, POST /predict {features: {name: value, ...}}
Requires models/global_model.joblib + models/scaler.joblib from run_experiments.py.
"""
import joblib, numpy as np
try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as e:
    raise SystemExit("Install api extras: pip install fastapi uvicorn") from e
from lef_ids.data import FEATURES
from lef_ids.explain import explain_linear

app = FastAPI(title="LEF-IDS Detection API", version="1.0.0")
_model = _scaler = None
def _load():
    global _model, _scaler
    if _model is None:
        _model = joblib.load("models/global_model.joblib"); _scaler = joblib.load("models/scaler.joblib")
    return _model, _scaler

class Flow(BaseModel):
    features: dict

@app.get("/health")
def health(): return {"status": "ok", "service": "LEF-IDS"}

@app.post("/predict")
def predict(flow: Flow):
    model, scaler = _load()
    x = np.array([[flow.features.get(f, 0.0) for f in FEATURES]], dtype=float)
    xs = scaler.transform(x); prob = float(model.predict_proba(xs)[0,1])
    return {"prediction": "Attack" if prob >= 0.5 else "Benign", "attack_probability": round(prob,4),
            "explanation": explain_linear(model, xs[0], FEATURES)}
