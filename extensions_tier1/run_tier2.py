"""LEF-IDS Tier-2 security extensions (poisoning + defence, differential privacy).

Same binary federated protocol as lef_ids/federated.py, seed 42, real
CICIoT2023 balanced 200k CSV, 5 clients, 10 rounds. Writes
extensions_tier1/results_tier2.json. Does NOT overwrite existing results.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from lef_ids.data import load_csv
from lef_ids.federated import partition, make_model
from lef_ids.evaluate import evaluate

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(BASE, "data", "ciciot2023_balanced_200k.csv")
OUT = os.path.join(BASE, "extensions_tier1")

def fedavg_variant(Xtr, ytr, client_idx, rounds=10, flip_clients=(), agg="mean", noise_sigma=0.0, seed=42):
    """FedAvg with label-flipping malicious clients, mean/median aggregation,
    and optional Gaussian noise on client updates (DP-style, no formal epsilon)."""
    rng = np.random.default_rng(seed)
    classes = np.array([0, 1])
    gm = make_model(); gm.partial_fit(Xtr[:2], ytr[:2], classes=classes)
    gm.coef_[:] = 0; gm.intercept_[:] = 0
    comm = 0; bpu = (Xtr.shape[1] + 1) * 8
    for _ in range(rounds):
        coefs, inters, weights = [], [], []
        for k, ci in enumerate(client_idx):
            y_local = (1 - ytr[ci]) if k in flip_clients else ytr[ci]
            m = make_model()
            m.partial_fit(Xtr[ci], y_local, classes=classes)
            m.coef_ = gm.coef_.copy(); m.intercept_ = gm.intercept_.copy()
            for _ in range(2):
                m.partial_fit(Xtr[ci], y_local, classes=classes)
            c, b = m.coef_.copy(), m.intercept_.copy()
            if noise_sigma:
                c = c + rng.normal(0, noise_sigma, size=c.shape)
                b = b + rng.normal(0, noise_sigma, size=b.shape)
            coefs.append(c); inters.append(b); weights.append(len(ci)); comm += bpu * 2
        if agg == "median":
            gm.coef_ = np.median(np.array(coefs), axis=0)
            gm.intercept_ = np.median(np.array(inters), axis=0)
        else:
            w = np.array(weights) / sum(weights)
            gm.coef_ = np.average(np.array(coefs), axis=0, weights=w)
            gm.intercept_ = np.average(np.array(inters), axis=0, weights=w)
    return gm, comm

def main():
    t0 = time.time()
    X_df, y, _ = load_csv(CSV)
    X = X_df.values.astype(float)
    seed = 42
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    idx = partition(Xtr_s, ytr, 5, "iid", seed)
    out = {"data_source": "real CSV: data/ciciot2023_balanced_200k.csv", "seed": seed,
           "protocol": "5 clients, 10 rounds, FedAvg, binary"}

    def run(label, **kw):
        gm, comm = fedavg_variant(Xtr_s, ytr, idx, **kw)
        r = evaluate(gm, Xte_s, yte, label)
        r["communication_bytes_total"] = int(comm)
        print(f"{label}: F1 {r['f1']:.4f} recall {r['recall_attack']:.4f} FPR {r['fpr']:.4f}")
        return r

    out["baseline_fedavg_mean"] = run("Baseline FedAvg (no attack)")
    out["poisoning"] = {
        "attack": "Label-flipping: malicious client(s) train on inverted labels (0<->1) every round.",
        "one_malicious_mean_agg": run("1 malicious client, mean aggregation", flip_clients=(0,)),
        "two_malicious_mean_agg": run("2 malicious clients, mean aggregation", flip_clients=(0, 1)),
        "one_malicious_median_agg": run("1 malicious client, median aggregation (defence)", flip_clients=(0,), agg="median"),
        "two_malicious_median_agg": run("2 malicious clients, median aggregation (defence)", flip_clients=(0, 1), agg="median"),
    }
    out["differential_privacy"] = {
        "method": "Gaussian noise N(0, sigma) added to each client's coef/intercept update each round. No formal (epsilon, delta) accounting computed — sigma is reported, epsilon is NOT claimed.",
        "runs": [run(f"DP noise sigma={s}", noise_sigma=s) for s in (0.01, 0.05, 0.1, 0.2)],
    }
    out["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "results_tier2.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT}/results_tier2.json in {out['total_seconds']}s")

if __name__ == "__main__":
    main()
