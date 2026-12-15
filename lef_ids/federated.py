"""Client partitioning + FedAvg federated training (SGD logistic model)."""
import numpy as np, time, pickle
from sklearn.linear_model import SGDClassifier

def make_model():
    return SGDClassifier(loss="log_loss", max_iter=1, warm_start=True,
                         learning_rate="constant", eta0=0.08, random_state=42)

def partition(X, y, n_clients, mode="iid", seed=42):
    rng = np.random.default_rng(seed); idx = np.arange(len(y))
    if mode == "iid":
        rng.shuffle(idx)
        return [c for c in np.array_split(idx, n_clients) if len(c)]
    # non-IID: label-skew via Dirichlet over clients per class
    parts = [[] for _ in range(n_clients)]
    for cls in np.unique(y):
        ci = idx[y == cls]; rng.shuffle(ci)
        props = rng.dirichlet([0.5]*n_clients)
        cuts = (np.cumsum(props)*len(ci)).astype(int)
        for k, chunk in enumerate(np.split(ci, cuts[:-1])):
            parts[k].extend(chunk.tolist())
    return [np.array(sorted(p)) for p in parts if p]

def fedavg_train(Xtr, ytr, client_idx, rounds=10):
    """Weighted FedAvg on coef_/intercept_. Returns (model, history, comm_bytes)."""
    classes = np.array([0,1]); n_feat = Xtr.shape[1]
    global_model = make_model(); global_model.partial_fit(Xtr[:2], ytr[:2], classes=classes)
    global_model.coef_[:] = 0; global_model.intercept_[:] = 0
    hist, comm = [], 0
    bytes_per_update = (n_feat+1)*8  # float64 coef + intercept
    for r in range(rounds):
        coefs, inters, weights = [], [], []
        for ci in client_idx:
            m = make_model()
            m.partial_fit(Xtr[ci], ytr[ci], classes=classes)  # init shapes
            m.coef_ = global_model.coef_.copy(); m.intercept_ = global_model.intercept_.copy()
            for _ in range(2):  # 2 local epochs
                m.partial_fit(Xtr[ci], ytr[ci], classes=classes)
            coefs.append(m.coef_); inters.append(m.intercept_)
            weights.append(len(ci)); comm += bytes_per_update*2
        w = np.array(weights)/sum(weights)
        global_model.coef_ = np.average(np.array(coefs), axis=0, weights=w)
        global_model.intercept_ = np.average(np.array(inters), axis=0, weights=w)
        hist.append({"round": r+1, "clients": len(client_idx), "bytes_cumulative": comm})
    return global_model, hist, comm

def model_size_bytes(model):
    return len(pickle.dumps(model))
