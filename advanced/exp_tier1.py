"""Tier 1: multi-class, multi-seed, threshold/calibration, explanation stability."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (f1_score, accuracy_score, classification_report,
    confusion_matrix, brier_score_loss, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def CATMAP(lab):
    u = str(lab).upper()
    if u.startswith("BENIGN"): return "Benign"
    if u.startswith("DDOS"): return "DDoS"
    if u.startswith("DOS"): return "DoS"
    if u.startswith("MIRAI"): return "Mirai"
    if u.startswith("RECON") or u == "VULNERABILITYSCAN": return "Recon"
    if "SPOOFING" in u or u.startswith("MITM"): return "Spoofing"
    if u == "DICTIONARYBRUTEFORCE": return "Brute Force"
    return "Web-based"

def multiclass():
    frames = []
    X, y, cats = load_csv(os.path.join(ROOT, "data", "Merged01.csv"))
    X = X.copy(); X["_cat"] = [CATMAP(c) for c in cats]; frames.append(X)
    raw = pd.read_csv(os.path.join(ROOT, "data", "BenignTraffic.csv"), low_memory=False)
    Xb = raw.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    Xb["_cat"] = "Benign"; frames.append(Xb)
    df = pd.concat(frames, ignore_index=True)
    df = df.fillna(df.median(numeric_only=True))
    rng = np.random.default_rng(42); keep = []
    for cat, g in df.groupby("_cat"):
        keep.append(g.sample(n=min(12000, len(g)), random_state=42))
    df = pd.concat(keep).sample(frac=1, random_state=42)
    classes = sorted(df["_cat"].unique()); c2i = {c: i for i, c in enumerate(classes)}
    yv = df["_cat"].map(c2i).values; Xv = df.drop(columns=["_cat"]).values.astype(float)
    feats = [c for c in df.columns if c != "_cat"]
    Xtr, Xte, ytr, yte = train_test_split(Xv, yv, test_size=0.25, random_state=42, stratify=yv)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    K = len(classes)
    def new_mc():
        return SGDClassifier(loss="log_loss", max_iter=1, warm_start=True,
                             learning_rate="constant", eta0=0.08, random_state=42)
    cen = new_mc()
    for _ in range(15): cen.partial_fit(Xtr, ytr, classes=np.arange(K))
    parts = partition(Xtr, ytr, 5, "iid", 42)
    glob = new_mc(); glob.partial_fit(Xtr[:K], ytr[:K], classes=np.arange(K)); glob.coef_[:] = 0; glob.intercept_[:] = 0
    for r in range(10):
        cs, ins, ws = [], [], []
        for ci in parts:
            m = new_mc(); m.partial_fit(Xtr[ci], ytr[ci], classes=np.arange(K))
            m.coef_ = glob.coef_.copy(); m.intercept_ = glob.intercept_.copy()
            for _ in range(2): m.partial_fit(Xtr[ci], ytr[ci], classes=np.arange(K))
            cs.append(m.coef_); ins.append(m.intercept_); ws.append(len(ci))
        w = np.array(ws)/sum(ws)
        glob.coef_ = np.average(np.array(cs), axis=0, weights=w)
        glob.intercept_ = np.average(np.array(ins), axis=0, weights=w)
    res = {"classes": classes, "class_counts": {c: int((yv == i).sum()) for c, i in c2i.items()},
           "n_train": int(len(ytr)), "n_test": int(len(yte)), "note": "cap 12,000 flows/class, seed 42"}
    for name, m in [("centralized_multinomial", cen), ("federated_multinomial", glob)]:
        p = m.predict(Xte)
        rep = classification_report(yte, p, target_names=classes, output_dict=True, zero_division=0)
        res[name] = {"accuracy": round(accuracy_score(yte, p), 4),
                     "macro_f1": round(f1_score(yte, p, average="macro"), 4),
                     "per_class_recall": {c: round(rep[c]["recall"], 4) for c in classes}}
        cm = confusion_matrix(yte, p)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(
            os.path.join(OUT, f"multiclass_cm_{name}.csv"))
        fig, ax = plt.subplots(figsize=(7, 6)); ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(K), classes, rotation=45, ha="left", fontsize=8)
        ax.set_yticks(range(K), classes, fontsize=8); ax.set_title(f"Multi-class confusion — {name}")
        fig.tight_layout(); fig.savefig(os.path.join(PLOTS, f"multiclass_cm_{name}.png"), dpi=110); plt.close(fig)
    save("multiclass", res)

def multiseed():
    seeds = [42, 1, 7, 123, 2024]; rows = []
    Xdf, ysyn, _ = generate_synthetic(20000, seed=42)
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(Xdf.values, ysyn, test_size=0.25, random_state=s, stratify=ysyn)
        sc = StandardScaler().fit(Xtr); a, b = sc.transform(Xtr), sc.transform(Xte)
        cen = LogisticRegression(max_iter=1000).fit(a, ytr)
        fed, _, _ = fedavg_train(a, ytr, partition(a, ytr, 5, "iid", s))
        rows.append({"dataset": "synthetic_demo", "seed": s,
                     "centralized_f1": round(f1_score(yte, cen.predict(b)), 4),
                     "federated_f1": round(f1_score(yte, fed.predict(b)), 4)})
    X, y, _ = load_csv(os.path.join(ROOT, "data", "ciciot2023_balanced_200k.csv")); Xv = X.values.astype(float)
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(Xv, y, test_size=0.25, random_state=s, stratify=y)
        sc = StandardScaler().fit(Xtr); a, b = sc.transform(Xtr), sc.transform(Xte)
        cen = LogisticRegression(max_iter=1000).fit(a, ytr)
        fed, _, _ = fedavg_train(a, ytr, partition(a, ytr, 5, "iid", s))
        rows.append({"dataset": "ciciot2023_200k", "seed": s,
                     "centralized_f1": round(f1_score(yte, cen.predict(b)), 4),
                     "federated_f1": round(f1_score(yte, fed.predict(b)), 4)})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "multiseed_runs.csv"), index=False)
    summ = {}
    for ds, g in df.groupby("dataset"):
        summ[ds] = {m: {"mean": round(g[m].mean(), 4), "std": round(g[m].std(ddof=1), 4)}
                    for m in ["centralized_f1", "federated_f1"]}
    save("multiseed", {"seeds": seeds, "summary_mean_std": summ, "runs": rows})

def threshold_calibration():
    Xtr, Xte, ytr, yte, feats, _ = load_real()
    fed, _, _ = fedavg_train(Xtr, ytr, partition(Xtr, ytr, 5, "iid", 42))
    proba = fed.predict_proba(Xte)[:, 1]
    rows = []
    for t in np.concatenate([np.arange(0.05, 0.96, 0.05), [0.97, 0.99, 0.995, 0.999]]):
        p = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, p, labels=[0, 1]).ravel()
        rows.append({"threshold": round(float(t), 2), "precision": round(tp/max(tp+fp, 1), 4),
                     "recall": round(tp/max(tp+fn, 1), 4),
                     "f1": round(f1_score(yte, p), 4), "fpr": round(fp/max(fp+tn, 1), 5)})
    tdf = pd.DataFrame(rows); tdf.to_csv(os.path.join(OUT, "threshold_sweep.csv"), index=False)
    best = tdf.loc[tdf.f1.idxmax()]
    low = tdf[tdf.fpr <= 0.001]
    bins = np.linspace(0, 1, 11); ece, rel = 0.0, []
    for i in range(10):
        m = (proba >= bins[i]) & (proba < bins[i+1] if i < 9 else proba <= 1)
        if m.sum() > 20:
            ece += m.mean()*abs(proba[m].mean() - yte[m].mean())
            rel.append((float(proba[m].mean()), float(yte[m].mean())))
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot([r[0] for r in rel], [r[1] for r in rel], "o-"); ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed attack fraction"); ax.set_title("Reliability diagram (federated, CICIoT2023)")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "reliability_diagram.png"), dpi=110); plt.close(fig)
    fpr_c, tpr_c, _ = roc_curve(yte, proba)
    fig, ax = plt.subplots(figsize=(4.5, 4.5)); ax.plot(fpr_c, tpr_c); ax.set_xscale("log")
    ax.set_xlabel("FPR (log)"); ax.set_ylabel("Recall"); ax.set_title("ROC — federated, CICIoT2023")
    fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "roc_curve.png"), dpi=110); plt.close(fig)
    save("threshold_calibration", {
        "best_f1_threshold": float(best.threshold), "best_f1": float(best.f1), "fpr_at_best": float(best.fpr),
        "recall_at_best": float(best.recall),
        "threshold_for_fpr_le_0.001": (float(low.threshold.iloc[0]) if len(low) else None),
        "recall_at_fpr_le_0.001": (float(low.recall.iloc[0]) if len(low) else None),
        "min_fpr_in_sweep": float(tdf.fpr.min()),
        "note_fpr_target": ("No threshold in [0.05, 0.999] reaches FPR <= 0.001: about 26 benign "
                            "flows are scored with probability > 0.999 (confident false positives), "
                            "so the FPR floor on this test set is ~0.104%."),
        "brier_score": round(float(brier_score_loss(yte, proba)), 5),
        "expected_calibration_error": round(float(ece), 5),
        "default_0.5_row": tdf[tdf.threshold == 0.5].iloc[0].to_dict()})

def explanation_stability():
    Xtr, Xte, ytr, yte, feats, _ = load_real()
    models = {}
    for s in [42, 1, 7]:
        m, _, _ = fedavg_train(Xtr, ytr, partition(Xtr, ytr, 5, "iid", s)); models[s] = m
    coefs = {s: m.coef_[0] for s, m in models.items()}
    rho = {}
    for a in coefs:
        for b in coefs:
            if a < b: rho[f"{a} vs {b}"] = round(float(spearmanr(coefs[a], coefs[b]).statistic), 4)
    tops = {s: set(np.array(feats)[np.argsort(-np.abs(c))[:10]]) for s, c in coefs.items()}
    jac = {}
    for a in tops:
        for b in tops:
            if a < b: jac[f"{a} vs {b}"] = round(len(tops[a] & tops[b])/len(tops[a] | tops[b]), 4)
    atk = Xte[yte == 1][:300]
    top1, top5j = [], []
    for x in atk:
        t1, t5 = [], []
        for m in models.values():
            order = np.argsort(-(m.coef_[0]*x))
            t1.append(feats[order[0]]); t5.append(set(np.array(feats)[order[:5]]))
        top1.append(len(set(t1)) == 1)
        top5j.append(np.mean([len(t5[i] & t5[j])/len(t5[i] | t5[j]) for i in range(3) for j in range(3) if i < j]))
    save("explanation_stability", {
        "coef_spearman_pairwise": rho, "top10_jaccard_pairwise": jac,
        "top1_feature_agreement_on_300_attack_flows": round(float(np.mean(top1)), 4),
        "mean_top5_jaccard_per_flow": round(float(np.mean(top5j)), 4),
        "note": "Same data split (seed 42); only client partition/training seed varies."})

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "multiclass"): run_guarded("multiclass", multiclass)
    if which in ("all", "multiseed"): run_guarded("multiseed", multiseed)
    if which in ("all", "threshold"): run_guarded("threshold_calibration", threshold_calibration)
    if which in ("all", "stability"): run_guarded("explanation_stability", explanation_stability)
