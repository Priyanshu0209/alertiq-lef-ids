import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from lef_ids.data import generate_synthetic
from lef_ids.federated import partition, fedavg_train
from lef_ids.explain import explain_linear
from sklearn.preprocessing import StandardScaler

def test_synthetic_shape_and_labels():
    X, y, cats = generate_synthetic(n=500, seed=1)
    assert X.shape == (500, 20) and set(np.unique(y)) == {0, 1}

def test_partition_iid_covers_all():
    _, y, _ = generate_synthetic(n=500, seed=1)
    parts = partition(np.zeros((500, 2)), y, 5, "iid")
    assert sum(len(p) for p in parts) == 500

def test_partition_non_iid_runs():
    _, y, _ = generate_synthetic(n=500, seed=1)
    parts = partition(np.zeros((500, 2)), y, 5, "non-iid")
    assert sum(len(p) for p in parts) == 500

def test_fedavg_and_explain():
    X, y, _ = generate_synthetic(n=1000, seed=2)
    Xs = StandardScaler().fit_transform(X.values)
    parts = partition(Xs, y, 3, "iid")
    m, hist, comm = fedavg_train(Xs, y, parts, rounds=3)
    assert comm > 0 and len(hist) == 3 and m.predict(Xs[:5]).shape == (5,)
    e = explain_linear(m, Xs[0], list(X.columns))
    assert len(e["top_features"]) == 5
