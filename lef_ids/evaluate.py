"""Evaluation: detection metrics + lightweight (size / latency / memory) metrics."""
import time, pickle, numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, average_precision_score)

def evaluate(model, X, y, name):
    t0 = time.perf_counter()
    for _ in range(20):  # warm, timed latency per-sample below
        model.predict(X[:50])
    t0 = time.perf_counter(); preds = model.predict(X); dt = time.perf_counter()-t0
    proba = model.predict_proba(X)[:,1] if hasattr(model, "predict_proba") else preds.astype(float)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0,1]).ravel()
    return {
        "model": name, "accuracy": round(float(accuracy_score(y,preds)),4),
        "precision": round(float(precision_score(y,preds,zero_division=0)),4),
        "recall_attack": round(float(recall_score(y,preds,zero_division=0)),4),
        "f1": round(float(f1_score(y,preds,zero_division=0)),4),
        "macro_f1": round(float(f1_score(y,preds,average="macro",zero_division=0)),4),
        "fpr": round(float(fp/(fp+tn)) if (fp+tn) else 0.0,4),
        "roc_auc": round(float(roc_auc_score(y,proba)),4),
        "pr_auc": round(float(average_precision_score(y,proba)),4),
        "confusion_matrix": [[int(tn),int(fp)],[int(fn),int(tp)]],
        "model_size_bytes": len(pickle.dumps(model)),
        "inference_latency_ms_per_sample": round(dt/len(y)*1000,4),
        "n_features": int(X.shape[1]),
    }
