"""Tier 2: poisoning + robust aggregation, differential privacy, FedProx,
Edge-IIoTset cross-dataset validation of the same pipeline."""
import os, sys, io
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.linear_model import SGDClassifier

def fed_custom(Xtr, ytr, parts, rounds=10, agg="mean", flip=set(), sigma=0.0, clip=1.0, seed=42):
    rng = np.random.default_rng(seed); classes = np.array([0, 1])
    g = make_model(); g.partial_fit(Xtr[:2], ytr[:2], classes=classes); g.coef_[:] = 0; g.intercept_[:] = 0
    for r in range(rounds):
        cs, ins, ws = [], [], []
        for k, ci in enumerate(parts):
            yy = 1 - ytr[ci] if k in flip else ytr[ci]
            m = make_model(); m.partial_fit(Xtr[ci], yy, classes=classes)
            m.coef_ = g.coef_.copy(); m.intercept_ = g.intercept_.copy()
            for _ in range(2): m.partial_fit(Xtr[ci], yy, classes=classes)
            cs.append(m.coef_); ins.append(m.intercept_); ws.append(len(ci))
        C = np.array(cs); I = np.array(ins); w = np.array(ws)/sum(ws)
        if agg == "mean":
            newc = np.average(C, axis=0, weights=w); newi = np.average(I, axis=0, weights=w)
        elif agg == "median":
            newc = np.median(C, axis=0); newi = np.median(I, axis=0)
        elif agg == "krum":
            n = len(parts); f = max(1, len(flip)); scores = []
            D = np.linalg.norm(C.reshape(n, -1)[:, None, :] - C.reshape(n, -1)[None, :, :], axis=2)
            for i in range(n):
                scores.append(np.sort(D[i])[1:n-f-1].sum())
            k = int(np.argmin(scores)); newc, newi = C[k], I[k]
        if sigma > 0:
            delta = newc - g.coef_; norm = np.linalg.norm(delta)
            if norm > clip: delta = delta*clip/norm
            newc = g.coef_ + delta + rng.normal(0, sigma, size=newc.shape)
        g.coef_, g.intercept_ = newc, newi
    return g

def score(m, Xte, yte):
    p = m.predict(Xte); tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
    return {"f1": round(float(f1_score(yte, p)), 4), "fpr": round(fp/max(fp+tn, 1), 5),
            "recall": round(tp/max(tp+fn, 1), 4)}

def poisoning():
    Xtr, Xte, ytr, yte, feats, _ = load_real(sample=100000)
    parts = partition(Xtr, ytr, 5, "iid", 42)
    res = {}
    res["clean_fedavg"] = score(fed_custom(Xtr, ytr, parts), Xte, yte)
    res["flip_1_of_5_fedavg"] = score(fed_custom(Xtr, ytr, parts, flip={0}), Xte, yte)
    res["flip_2_of_5_fedavg"] = score(fed_custom(Xtr, ytr, parts, flip={0, 1}), Xte, yte)
    res["flip_2_of_5_median"] = score(fed_custom(Xtr, ytr, parts, agg="median", flip={0, 1}), Xte, yte)
    res["flip_2_of_5_krum"] = score(fed_custom(Xtr, ytr, parts, agg="krum", flip={0, 1}), Xte, yte)
    res["note"] = "Label-flipping: malicious clients train on inverted labels every round. CICIoT2023 100k subset, IID, 10 rounds."
    save("poisoning", res)

def diffpriv():
    Xtr, Xte, ytr, yte, feats, _ = load_real(sample=100000)
    parts = partition(Xtr, ytr, 5, "iid", 42)
    SIGMAS = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5]
    res = {}
    for sigma in SIGMAS:
        m = fed_custom(Xtr, ytr, parts, sigma=sigma, seed=7)
        res[f"sigma_{sigma}"] = score(m, Xte, yte)
    res["note"] = ("Gaussian noise added to the aggregated update each round after "
                   "clipping the update norm to 1.0. sigma is the noise multiplier; "
                   "formal epsilon accounting (RDP/moments accountant) is NOT performed, "
                   "so no (epsilon, delta)-DP claim is made.")
    save("differential_privacy", res)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    xs = SIGMAS
    ys = [res[f"sigma_{s}"]["f1"] for s in xs]
    fig, ax = plt.subplots(figsize=(5, 3.6)); ax.plot(xs, ys, "o-")
    ax.set_xlabel("Noise multiplier sigma"); ax.set_ylabel("Attack F1")
    ax.set_title("Privacy-utility trade-off (update noise)"); fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "dp_tradeoff.png"), dpi=110); plt.close(fig)

def fedprox():
    Xtr, Xte, ytr, yte, feats, _ = load_real(sample=60000)
    parts = partition(Xtr, ytr, 5, "noniid", 42)
    def run(mu, rounds=15, lr=0.3):
        w = np.zeros(Xtr.shape[1]); b = 0.0; hist = []
        for r in range(rounds):
            ws, bs, ns = [], [], []
            for ci in parts:
                Xc, yc = Xtr[ci], ytr[ci].astype(float); lw, lb = w.copy(), b
                for _ in range(2):
                    p = 1/(1+np.exp(-(Xc @ lw + lb)))
                    gw = Xc.T @ (p - yc)/len(yc) + mu*(lw - w)
                    gb = np.mean(p - yc) + mu*(lb - b)
                    lw -= lr*gw; lb -= lr*gb
                ws.append(lw); bs.append(lb); ns.append(len(ci))
            w = np.average(np.array(ws), axis=0, weights=ns); b = float(np.average(bs, weights=ns))
            proba = 1/(1+np.exp(-(Xte @ w + b)))
            hist.append(round(float(f1_score(yte, (proba >= 0.5).astype(int))), 4))
        return hist
    res = {}
    for mu in [0.0, 0.01, 0.1, 1.0]:
        h = run(mu)
        res[f"mu_{mu}"] = {"final_f1": h[-1], "f1_by_round": h,
                           "first_round_f1_ge_0.98": next((i+1 for i, v in enumerate(h) if v >= 0.98), None)}
    res["note"] = ("Full-batch GD local solver (mu=0 equals FedAvg with this solver); "
                   "non-IID Dirichlet alpha=0.5 partition of a 60k CICIoT2023 subset.")
    save("fedprox", res)

def cross_dataset():
    api = requests.get("https://huggingface.co/api/datasets/RonaldoMPF/Edge-IIoTset/tree/main",
                       timeout=30).json()
    files = [f["path"] for f in api if f.get("type") == "file" and f["path"].endswith(".csv")]
    target = next((f for f in files if "DNN" in f or "ML" in f), files[0] if files else None)
    res = {"mirror": "RonaldoMPF/Edge-IIoTset (Hugging Face mirror of Edge-IIoTset)", "file": target}
    url = f"https://huggingface.co/datasets/RonaldoMPF/Edge-IIoTset/resolve/main/{target}"
    df = pd.read_csv(url, nrows=300000, low_memory=False)
    res["columns_sample"] = list(df.columns)[:12]; res["rows_used"] = int(len(df))
    lab = next(c for c in df.columns if c.strip().lower() in ("attack_label", "attack", "label"))
    y = df[lab].astype(str).str.lower().isin(["1", "attack", "true"]).astype(int).values
    if y.sum() in (0, len(y)):
        typ = next(c for c in df.columns if "attack_type" in c.lower())
        y = (df[typ].astype(str).str.lower() != "normal").astype(int).values
    X = df.select_dtypes(include=[np.number]).drop(columns=[lab], errors="ignore")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median(numeric_only=True)).values.astype(float)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y), size=min(120000, len(y)), replace=False); X, y = X[idx], y[idx]
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    fed, _, _ = fedavg_train(Xtr, ytr, partition(Xtr, ytr, 5, "iid", 42))
    cen = SGDClassifier(loss="log_loss", max_iter=1000, random_state=42).fit(Xtr, ytr)
    res["attack_share"] = round(float(y.mean()), 4)
    res["centralized"] = evaluate(cen, Xte, yte, "centralized_edge")
    res["federated_iid"] = evaluate(fed, Xte, yte, "federated_edge")
    res["note"] = ("Same LEF-IDS pipeline (preprocessing, FedAvg logistic, metrics) trained and "
                   "tested on Edge-IIoTset: method-level cross-dataset validation. It is NOT "
                   "zero-shot transfer - the two datasets share no common feature schema. "
                   "CAUTION: both models separate this mirror's preprocessed test split perfectly "
                   "(F1 1.0). Perfect scores on the ML-EdgeIIoT preprocessed features are commonly "
                   "reported and indicate near-separable/leakage-prone features in the preprocessed "
                   "release, so this result evidences pipeline portability, not real-world accuracy.")
    save("cross_dataset_edge_iiotset", res)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "poisoning"): run_guarded("poisoning", poisoning)
    if which in ("all", "dp"): run_guarded("differential_privacy", diffpriv)
    if which in ("all", "fedprox"): run_guarded("fedprox", fedprox)
    if which in ("all", "cross"): run_guarded("cross_dataset_edge_iiotset", cross_dataset)
