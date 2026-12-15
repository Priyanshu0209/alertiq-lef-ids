"""Data module: synthetic IoT flow generator + real CSV loader.

Synthetic data is for demonstration / smoke-testing ONLY and is clearly
labelled as such in every report. To use a real benchmark, download
CICIoT2023 / Edge-IIoTset, place the CSVs in data/ and call load_csv()
(or pass --csv to run_experiments.py). Label column is auto-detected
('label' / 'Label' / 'attack' / 'class') and mapped to Benign=0 / Attack=1,
with the original category kept for multi-class analysis.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "flow_duration", "total_fwd_packets", "total_bwd_packets",
    "total_len_fwd_packets", "total_len_bwd_packets",
    "fwd_packet_len_mean", "bwd_packet_len_mean",
    "flow_bytes_per_sec", "flow_packets_per_sec",
    "flow_iat_mean", "flow_iat_std", "fwd_iat_mean",
    "syn_flag_count", "ack_flag_count", "psh_flag_count", "rst_flag_count",
    "down_up_ratio", "average_packet_size",
    "init_win_bytes_forward", "min_seg_size_forward",
]
CATEGORIES = ["Benign", "DDoS", "DoS", "Recon", "BruteForce", "Spoofing", "Mirai"]

# Per-category multiplicative shifts (log-space means) over a benign base.
_SHIFTS = {
    "Benign":     [0,.0,0,0,0,0,0,0,0,.3,.0,.3, -1.2,.2,0,-1.5, 0,0,.2,0],
    "DDoS":       [.4,1.4,0.3,1.2,0.2,.1,.0,1.7,1.8,-.8,-.2,-.8, 1.5,-.3,.2,.4, -.6,.0,-.2,0],
    "DoS":        [1.0,1.0,0.2,1.0,0.1,.2,.0,1.2,1.2,-.5,0,-.5, 1.0,0,.3,.5, -.4,.1,0,0],
    "Recon":      [-.6,.2,.8,.0,.6,.0,.1,-.3,.4,.0,.4,.0, 1.2,-.5,-.8,-.2, .5,-.2,-.4,-.3],
    "BruteForce": [.8,.7,.7,.5,.5,-.2,-.2,.2,.3,.2,.2,.2, .6,.4,.8,.2, .0,-.3,0,-.2],
    "Spoofing":   [.2,.3,.3,.3,.3,.0,.0,.1,.1,.1,.3,.1, -.2,.2,.0,.9, .1,.0,.6,.4],
    "Mirai":      [-.3,1.1,.2,1.0,.1,.3,.0,1.4,1.5,-.7,-.1,-.7, 1.3,-.2,.5,.3, -.5,.2,-.3,0],
}
_BASE = np.array([10.5,2.2,1.8,6.5,6.0,5.3,5.2,8.0,1.5,10.0,9.0,9.8,
                  0.4,1.2,0.8,0.2,0.0,5.6,7.5,3.5])

def generate_synthetic(n=20000, seed=42, attack_ratio=0.45):
    """Generate labelled IoT-like flow records. Returns (X_df, y_binary, category)."""
    rng = np.random.default_rng(seed)
    cats, rows = [], []
    attack_cats = CATEGORIES[1:]
    for _ in range(n):
        if rng.random() < attack_ratio:
            cat = attack_cats[rng.integers(0, len(attack_cats))]
        else:
            cat = "Benign"
        mu = _BASE + np.array(_SHIFTS[cat])
        x = rng.normal(mu, 0.55)
        # flag counts are count-like
        for i in (12,13,14,15):
            x[i] = np.maximum(0, np.round(np.exp(x[i]-1.0)*rng.random()+ (x[i]>1.0)))
        x = np.exp(x) if False else x  # keep log-space features (model scales them)
        rows.append(x); cats.append(cat)
    X = pd.DataFrame(rows, columns=FEATURES)
    cats = np.array(cats)
    y = (cats != "Benign").astype(int)
    return X, y, cats

LEAKAGE = {"flow_id","id","src_ip","dst_ip","source_ip","destination_ip",
           "src_port","timestamp","time","attack_name"}

def load_csv(path, label_col=None):
    df = pd.read_csv(path, low_memory=False)
    if label_col is None:
        for c in df.columns:
            if c.strip().lower() in ("label","attack","class","category","type"):
                label_col = c; break
    if label_col is None:
        raise ValueError("No label column found; pass label_col explicitly.")
    cats = df[label_col].astype(str).str.strip()
    y = (~cats.str.lower().isin(["benign","normal","0","benigntraffic"])).astype(int).values
    drop = [c for c in df.columns if c.strip().lower() in LEAKAGE or c == label_col]
    X = df.drop(columns=drop, errors="ignore").select_dtypes(include=[np.number])
    X = X.replace([np.inf,-np.inf], np.nan).fillna(X.median(numeric_only=True))
    # plain NumPy containers (pandas 3 Arrow-backed arrays break sklearn indexing)
    return X.astype(float), y, np.asarray(cats, dtype=object)
