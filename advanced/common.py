"""Shared helpers for the advanced (Tier 1-3) experiments."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lef_ids.data import load_csv, generate_synthetic, FEATURES
from lef_ids.federated import partition, fedavg_train, make_model
from lef_ids.evaluate import evaluate

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "advanced_results")
PLOTS = os.path.join(OUT, "plots")
os.makedirs(PLOTS, exist_ok=True)

def save(name, obj):
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print("saved", name)

def load_real(sample=None, seed=42):
    """Balanced CICIoT2023 subset -> scaled split (same protocol as main run)."""
    X, y, cats = load_csv(os.path.join(ROOT, "data", "ciciot2023_balanced_200k.csv"))
    Xv = X.values.astype(float)
    if sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=sample, replace=False)
        Xv, y, cats = Xv[idx], y[idx], cats[idx]
    Xtr, Xte, ytr, yte = train_test_split(Xv, y, test_size=0.25, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte, list(X.columns), sc

def run_guarded(name, fn):
    try:
        fn()
    except Exception as e:
        import traceback; traceback.print_exc()
        save(name + "_ERROR", {"error": str(e)})
