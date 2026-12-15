"""LEF-IDS experiment runner.

Usage:
  python run_experiments.py                 # synthetic demo dataset (labelled as such)
  python run_experiments.py --csv data/ciciot2023.csv   # real benchmark CSV

Runs, on one identical held-out test set:
  1. Centralized logistic (SGD)   2. Centralized Random Forest (reference)
  3. Local-only (mean of clients) 4. Federated IID  (5 clients, 10 rounds)
  5. Federated non-IID            6. Federated 3 and 10 clients
  7. Federated with top-10 features only (lightweight ablation)
Saves results/metrics.json, results/metrics.csv, results/plots/*.png,
results/sample_explanations.json and models/global_model.joblib
"""
import argparse, json, os, time, sys
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from lef_ids.data import generate_synthetic, load_csv, FEATURES
from lef_ids.federated import partition, fedavg_train, make_model
from lef_ids.evaluate import evaluate
from lef_ids.explain import explain_linear, global_importance

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default=None)
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default=""); ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    results_dir = f"{a.outdir}/results" if a.outdir else "results"
    models_dir = f"{a.outdir}/models" if a.outdir else "models"
    os.makedirs(f"{results_dir}/plots", exist_ok=True); os.makedirs(models_dir, exist_ok=True)
    if a.csv:
        X_df, y, cats = load_csv(a.csv); source = f"real CSV: {a.csv}"
        feature_names = list(X_df.columns)
    else:
        X_df, y, cats = generate_synthetic(n=a.n, seed=a.seed)
        source = "SYNTHETIC demo data (not a benchmark - replace with CICIoT2023 for final viva numbers)"
        feature_names = FEATURES
    print(f"Data source: {source}\nRows={len(y)}  Attack={int(y.sum())} ({y.mean()*100:.1f}%)  Features={X_df.shape[1]}")
    print("Categories:", dict(pd.Series(cats).value_counts()))
    X = X_df.values.astype(float)
    if a.max_rows and len(y) > a.max_rows:
        X, _Xr, y, _yr, cats, _cr = train_test_split(X, y, cats, train_size=a.max_rows, random_state=a.seed, stratify=y)
        X_df = X_df.iloc[:0]  # X/y/cats now hold the stratified subsample
        print(f"Subsampled to {len(y)} rows (stratified by binary label, seed {a.seed})")
    Xtr, Xte, ytr, yte, ctr, cte = train_test_split(X, y, cats, test_size=0.25, random_state=a.seed, stratify=y)
    scaler = StandardScaler().fit(Xtr)  # train-only fitting: no leakage
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    joblib.dump(scaler, f"{models_dir}/scaler.joblib")
    results, t_start = [], time.time()

    # 1. Centralized logistic
    m = SGDClassifier(loss="log_loss", max_iter=1000, random_state=a.seed).fit(Xtr_s, ytr)
    results.append(evaluate(m, Xte_s, yte, "Centralized Logistic (SGD)"))
    # 2. Centralized Random Forest reference (larger model)
    rf = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=a.seed).fit(Xtr_s, ytr)
    results.append(evaluate(rf, Xte_s, yte, "Centralized Random Forest (reference)"))
    joblib.dump(rf, f"{models_dir}/centralized_rf.joblib")

    # 3. Local-only: train per client, average their test metrics via best single-client proxy
    idx_iid = partition(Xtr_s, ytr, 5, "iid", a.seed)
    local_scores = []
    for ci in idx_iid:
        if len(np.unique(ytr[ci])) < 2: continue
        lm = SGDClassifier(loss="log_loss", max_iter=1000, random_state=a.seed).fit(Xtr_s[ci], ytr[ci])
        local_scores.append(evaluate(lm, Xte_s, yte, "local"))
    avg = {k: round(float(np.mean([s[k] for s in local_scores])),4) for k in
           ["accuracy","precision","recall_attack","f1","macro_f1","fpr","roc_auc","pr_auc"]}
    results.append({"model": "Local-only (avg of 5 clients)", **avg,
                    "confusion_matrix": local_scores[0]["confusion_matrix"],
                    "model_size_bytes": local_scores[0]["model_size_bytes"],
                    "inference_latency_ms_per_sample": local_scores[0]["inference_latency_ms_per_sample"],
                    "n_features": int(Xtr_s.shape[1])})

    # 4-6. Federated variants
    fed_models = {}
    for label, mode, ncl, rounds in [("Federated IID (5 clients, 10 rounds)","iid",5,10),
                                     ("Federated non-IID (5 clients, 10 rounds)","non-iid",5,10),
                                     ("Federated IID (3 clients, 10 rounds)","iid",3,10),
                                     ("Federated IID (10 clients, 10 rounds)","iid",10,10)]:
        idx = partition(Xtr_s, ytr, ncl, mode, a.seed)
        gm, hist, comm = fedavg_train(Xtr_s, ytr, idx, rounds=rounds)
        r = evaluate(gm, Xte_s, yte, label); r["communication_bytes_total"] = int(comm)
        r["bytes_per_client_per_round"] = int(comm/max(ncl*rounds,1))
        results.append(r); fed_models[label] = (gm, hist)
    global_model = fed_models["Federated IID (5 clients, 10 rounds)"][0]
    joblib.dump(global_model, f"{models_dir}/global_model.joblib")

    # 7. Feature-reduction ablation: top-10 features by |coef|
    imp = global_importance(global_model, feature_names); top10 = [d["feature"] for d in imp[:10]]
    cols = [feature_names.index(f) for f in top10]
    idx10 = partition(Xtr_s[:,cols], ytr, 5, "iid", a.seed)
    gm10, _, comm10 = fedavg_train(Xtr_s[:,cols], ytr, idx10, rounds=10)
    r = evaluate(gm10, Xte_s[:,cols], yte, "Federated IID - top 10 features only")
    r["communication_bytes_total"] = int(comm10); results.append(r)

    # Explanations for sample attack predictions
    probs = global_model.predict_proba(Xte_s)[:,1]; sample_idx = np.argsort(-probs)[:5]
    explanations = []
    for i in sample_idx:
        explanations.append({"test_index": int(i), "true_label": int(yte[i]),
            "category": str(cte[i]), "attack_probability": round(float(probs[i]),4),
            **explain_linear(global_model, Xte_s[i], feature_names)})
    with open(f"{results_dir}/sample_explanations.json","w") as f: json.dump(explanations, f, indent=2)
    with open(f"{results_dir}/global_feature_importance.json","w") as f: json.dump(imp, f, indent=2)

    df = pd.DataFrame(results); df.to_csv(f"{results_dir}/metrics.csv", index=False)
    meta = {"data_source": source, "seed": a.seed, "n_rows": int(len(y)), "attack_ratio": round(float(y.mean()),4),
            "features": feature_names, "top10_features": top10, "results": results,
            "federated_rounds_history": fed_models["Federated IID (5 clients, 10 rounds)"][1],
            "total_experiment_seconds": round(time.time()-t_start,1)}
    with open(f"{results_dir}/metrics.json","w") as f: json.dump(meta, f, indent=2)

    # Plots
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plot_df = df.set_index("model")
        plot_df[["f1","macro_f1"]].plot(kind="barh", figsize=(9,5), title="LEF-IDS: F1 comparison")
        plt.tight_layout(); plt.savefig(f"{results_dir}/plots/f1_comparison.png", dpi=150); plt.close()
        cm = np.array(results[3]["confusion_matrix"])
        plt.figure(figsize=(4,4)); plt.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2): plt.text(j,i,int(cm[i,j]),ha="center",va="center")
        plt.xticks([0,1],["Benign","Attack"]); plt.yticks([0,1],["Benign","Attack"])
        plt.title("Federated IID - Confusion Matrix"); plt.tight_layout()
        plt.savefig(f"{results_dir}/plots/confusion_matrix_federated.png", dpi=150); plt.close()
        names = [d["feature"] for d in imp[:10]][::-1]; vals = [d["abs_coef"] for d in imp[:10]][::-1]
        plt.figure(figsize=(8,5)); plt.barh(names, vals); plt.title("Global feature importance (|coef|)")
        plt.tight_layout(); plt.savefig(f"{results_dir}/plots/feature_importance.png", dpi=150); plt.close()
    except Exception as e:
        print("Plotting skipped:", e)
    print(df[["model","accuracy","precision","recall_attack","f1","macro_f1","fpr","roc_auc","model_size_bytes","inference_latency_ms_per_sample"]].to_string(index=False))
    print("\nSaved: results/metrics.json, results/metrics.csv, results/sample_explanations.json, models/global_model.joblib")

if __name__ == "__main__":
    main()
