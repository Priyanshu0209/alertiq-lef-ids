"""LEF-IDS Tier-1 extensions (separate from results/ and real_run/).

Runs on the real CICIoT2023 balanced 200k CSV already in data/:
  1. Multi-seed binary experiments (seeds 42, 1, 2, 3, 4):
     Centralized Logistic, Federated IID, Federated non-IID -> mean +/- std.
  2. Multi-class attack classification (8 classes: Benign + 7 attack groups
     mapped from the 33 raw CICIoT2023 labels) - centralized + federated IID.
  3. Threshold sweep + Platt calibration (proper calib/eval split) on the
     seed-42 federated IID binary model.
  4. Explanation stability: top-5 linear-contribution features of the global
     model vs each of the 5 local client models, mean pairwise Jaccard.

Writes extensions_tier1/results_tier1.json. Does NOT overwrite results/,
real_run/, models/ or any report/doc.
"""
import json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, roc_auc_score, brier_score_loss)
from lef_ids.data import load_csv
from lef_ids.federated import partition, fedavg_train, make_model
from lef_ids.evaluate import evaluate
from lef_ids.explain import explain_linear

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(BASE, "data", "ciciot2023_balanced_200k.csv")
OUT = os.path.join(BASE, "extensions_tier1")
os.makedirs(OUT, exist_ok=True)

CLASSES8 = ["Benign", "DDoS", "DoS", "Recon", "BruteForce", "Spoofing", "Mirai", "Web"]

def map_label(l):
    if l == "BenignTraffic":
        return "Benign"
    if l.startswith("DDOS"):
        return "DDoS"
    if l.startswith("DOS"):
        return "DoS"
    if l.startswith("MIRAI"):
        return "Mirai"
    if l.startswith("RECON") or l == "VULNERABILITYSCAN":
        return "Recon"
    if l in ("DNS_SPOOFING", "MITM-ARPSPOOFING"):
        return "Spoofing"
    if l == "DICTIONARYBRUTEFORCE":
        return "BruteForce"
    return "Web"  # BROWSERHIJACKING, SQLINJECTION, XSS, COMMANDINJECTION, BACKDOOR_MALWARE, UPLOADING_ATTACK

def fedavg_general(Xtr, ytr, client_idx, classes, rounds=10):
    """FedAvg generalised to any number of classes (same protocol as federated.py)."""
    classes = np.asarray(classes)
    gm = make_model()
    gm.partial_fit(Xtr[:2], ytr[:2], classes=classes)
    gm.coef_[:] = 0; gm.intercept_[:] = 0
    comm = 0; bpu = (Xtr.shape[1] + 1) * 8 * len(classes)
    for _ in range(rounds):
        coefs, inters, weights = [], [], []
        for ci in client_idx:
            m = make_model()
            m.partial_fit(Xtr[ci], ytr[ci], classes=classes)
            m.coef_ = gm.coef_.copy(); m.intercept_ = gm.intercept_.copy()
            for _ in range(2):
                m.partial_fit(Xtr[ci], ytr[ci], classes=classes)
            coefs.append(m.coef_); inters.append(m.intercept_)
            weights.append(len(ci)); comm += bpu * 2
        w = np.array(weights) / sum(weights)
        gm.coef_ = np.average(np.array(coefs), axis=0, weights=w)
        gm.intercept_ = np.average(np.array(inters), axis=0, weights=w)
    return gm, comm

def main():
    t0 = time.time()
    X_df, y, cats = load_csv(CSV)
    print(f"Loaded {len(y)} rows, {X_df.shape[1]} features, attack {y.mean():.3f}")
    groups = np.array([map_label(c) for c in cats])
    print("8-class counts:", dict(pd.Series(groups).value_counts()))
    X = X_df.values.astype(float)
    out = {"data_source": f"real CSV: data/ciciot2023_balanced_200k.csv",
           "n_rows": int(len(y)), "features": list(X_df.columns)}

    # ---- 1. Multi-seed binary ----
    seeds = [42, 1, 2, 3, 4]
    per_seed = []
    for seed in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
        sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
        row = {"seed": seed}
        m = SGDClassifier(loss="log_loss", max_iter=1000, random_state=seed).fit(Xtr_s, ytr)
        row["centralized"] = evaluate(m, Xte_s, yte, "centralized")
        idx = partition(Xtr_s, ytr, 5, "iid", seed)
        gm, _, _ = fedavg_train(Xtr_s, ytr, idx, rounds=10)
        row["federated_iid"] = evaluate(gm, Xte_s, yte, "federated_iid")
        idxn = partition(Xtr_s, ytr, 5, "non-iid", seed)
        gmn, _, _ = fedavg_train(Xtr_s, ytr, idxn, rounds=10)
        row["federated_noniid"] = evaluate(gmn, Xte_s, yte, "federated_noniid")
        per_seed.append(row)
        print(f"seed {seed}: central F1 {row['centralized']['f1']:.4f} | "
              f"fed-IID F1 {row['federated_iid']['f1']:.4f} | fed-nonIID F1 {row['federated_noniid']['f1']:.4f}")
    def mean_std(key, metric):
        vals = [r[key][metric] for r in per_seed]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4),
                "values": [round(float(v), 4) for v in vals]}
    out["multi_seed"] = {
        "seeds": seeds,
        "note": "Same 75/25 stratified split protocol as run_experiments.py; Random Forest not repeated per seed (single-seed F1 0.9909 in real_run).",
        "centralized": {m: mean_std("centralized", m) for m in ["f1", "macro_f1", "fpr", "roc_auc", "accuracy"]},
        "federated_iid": {m: mean_std("federated_iid", m) for m in ["f1", "macro_f1", "fpr", "roc_auc", "accuracy"]},
        "federated_noniid": {m: mean_std("federated_noniid", m) for m in ["f1", "macro_f1", "fpr", "roc_auc", "accuracy"]},
        "per_seed": [{ "seed": r["seed"],
                       "centralized_f1": r["centralized"]["f1"], "federated_iid_f1": r["federated_iid"]["f1"],
                       "federated_noniid_f1": r["federated_noniid"]["f1"]} for r in per_seed],
    }

    # ---- 2/3/4 use seed 42 ----
    seed = 42
    y8 = np.array([CLASSES8.index(g) for g in groups])
    Xtr, Xte, ytr, yte, gtr, gte, y8tr, y8te = train_test_split(
        X, y, groups, y8, test_size=0.25, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    feat_names = list(X_df.columns)

    # ---- 2. Multi-class ----
    mc = {}
    cmodel = SGDClassifier(loss="log_loss", max_iter=1000, random_state=seed).fit(Xtr_s, y8tr)
    pred = cmodel.predict(Xte_s)
    mc["centralized"] = {
        "accuracy": round(float(accuracy_score(y8te, pred)), 4),
        "macro_f1": round(float(f1_score(y8te, pred, average="macro", zero_division=0)), 4),
        "per_class_recall": {CLASSES8[i]: round(float(recall_score(y8te, pred, labels=[i], average="macro", zero_division=0)), 4)
                             for i in range(8)},
        "per_class_support_test": {CLASSES8[i]: int((y8te == i).sum()) for i in range(8)},
        "confusion_matrix": confusion_matrix(y8te, pred, labels=list(range(8))).tolist(),
        "model_size_bytes": int(len(__import__("pickle").dumps(cmodel))),
    }
    idx = partition(Xtr_s, y8tr, 5, "iid", seed)
    gm8, comm8 = fedavg_general(Xtr_s, y8tr, idx, classes=list(range(8)), rounds=10)
    pred8 = gm8.predict(Xte_s)
    mc["federated_iid"] = {
        "accuracy": round(float(accuracy_score(y8te, pred8)), 4),
        "macro_f1": round(float(f1_score(y8te, pred8, average="macro", zero_division=0)), 4),
        "per_class_recall": {CLASSES8[i]: round(float(recall_score(y8te, pred8, labels=[i], average="macro", zero_division=0)), 4)
                             for i in range(8)},
        "confusion_matrix": confusion_matrix(y8te, pred8, labels=list(range(8))).tolist(),
        "model_size_bytes": int(len(__import__("pickle").dumps(gm8))),
        "communication_bytes_total": int(comm8),
    }
    print("Multi-class central macro-F1", mc["centralized"]["macro_f1"],
          "| federated macro-F1", mc["federated_iid"]["macro_f1"])
    print("  per-class recall (federated):", mc["federated_iid"]["per_class_recall"])
    out["multi_class"] = {"classes": CLASSES8,
        "note": "Web (52 rows) and BruteForce (29 rows) are extremely rare in the balanced 200k subset, so their test recall is noisy (test support 13 and 7). Do not over-claim on those two classes.",
        **mc}

    # ---- 3. Threshold sweep + Platt calibration (binary federated IID, seed 42) ----
    idxb = partition(Xtr_s, ytr, 5, "iid", seed)
    gmb, _, _ = fedavg_train(Xtr_s, ytr, idxb, rounds=10)
    proba = gmb.predict_proba(Xte_s)[:, 1]
    sweep = []
    for th in [round(0.05 * i, 2) for i in range(2, 19)]:
        pr = (proba >= th).astype(int)
        sweep.append({"threshold": th,
                      "f1": round(float(f1_score(yte, pr, zero_division=0)), 4),
                      "recall": round(float(recall_score(yte, pr, zero_division=0)), 4),
                      "fpr": round(float(((pr == 1) & (yte == 0)).sum() / max((yte == 0).sum(), 1)), 4)})
    best = max(sweep, key=lambda d: d["f1"])
    # Platt calibration on a proper split of the test set
    p_cal, p_ev, y_cal, y_ev = train_test_split(proba, yte, test_size=0.5, random_state=seed, stratify=yte)
    brier_before = round(float(brier_score_loss(y_ev, p_ev)), 4)
    platt = LogisticRegression().fit(p_ev.reshape(-1, 1) if False else p_cal.reshape(-1, 1), y_cal)
    p_calibrated = platt.predict_proba(p_ev.reshape(-1, 1))[:, 1]
    brier_after = round(float(brier_score_loss(y_ev, p_calibrated)), 4)
    out["threshold_calibration"] = {
        "model": "Federated IID binary, seed 42", "sweep": sweep,
        "best_f1_threshold": best,
        "at_0.5": [s for s in sweep if s["threshold"] == 0.5][0],
        "platt_calibration": {"brier_before": brier_before, "brier_after": brier_after,
                              "note": "Platt (logistic) fitted on half the test set, evaluated on the other half."}}
    print("Threshold best:", best, "| at 0.5:", out["threshold_calibration"]["at_0.5"],
          "| Brier", brier_before, "->", brier_after)

    # ---- 4. Explanation stability ----
    # 30 highest-probability attack flows; top-5 features from global vs each local client model
    order = np.argsort(-proba)[:30]
    global_tops = []
    for i in order:
        global_tops.append({d["feature"] for d in explain_linear(gmb, Xte_s[i], feat_names)["top_features"]})
    jaccards, overlaps = [], []
    for ci in idxb:
        if len(np.unique(ytr[ci])) < 2:
            continue
        lm = SGDClassifier(loss="log_loss", max_iter=1000, random_state=seed).fit(Xtr_s[ci], ytr[ci])
        for k, i in enumerate(order):
            lt = {d["feature"] for d in explain_linear(lm, Xte_s[i], feat_names)["top_features"]}
            gt = global_tops[k]
            jaccards.append(len(gt & lt) / max(len(gt | lt), 1))
            overlaps.append(len(gt & lt))
    out["explanation_stability"] = {
        "n_flows": 30, "n_local_models": 5,
        "mean_top5_jaccard_global_vs_local": round(float(np.mean(jaccards)), 4),
        "mean_top5_overlap_out_of_5": round(float(np.mean(overlaps)), 2),
        "note": "Jaccard of top-5 linear-contribution features, global federated model vs each local client model, on the 30 highest-probability attack test flows."}
    print("Explanation stability mean Jaccard:", out["explanation_stability"]["mean_top5_jaccard_global_vs_local"])

    out["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "results_tier1.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {OUT}/results_tier1.json in {out['total_seconds']}s")

if __name__ == "__main__":
    main()
