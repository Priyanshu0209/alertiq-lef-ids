"""Sample CICIoT2023 (or Edge-IIoTset) CSVs down to a laptop-sized file.

Why this exists: the full CICIoT2023 release is tens of millions of flows
(47 features; one DDoS subset alone is ~22M rows) spread over one CSV per
attack. Feeding all of it to run_experiments.py on a laptop would take very
long and use a lot of memory -- the Random Forest reference alone trains 50
trees. A stratified sample keeps the attack mix and gives honest benchmark
numbers on the same pipeline.

Usage (from the LEF-IDS_Project folder):
  # after downloading the CSVs into data/ciciot2023/ (one file per attack):
  python sample_ciciot2023.py data/ciciot2023/*.csv --n 20000 -o data/ciciot2023_sample.csv
  python run_experiments.py --csv data/ciciot2023_sample.csv

Notes:
- Sampling is stratified by the label column (auto-detected, same rules as
  lef_ids.data.load_csv): every attack type keeps its share, benign included.
- Files that contain only one class are still sampled (with a warning) --
  concatenate benign + attack files so the sample has both classes.
- IMPORTANT: run_experiments.py overwrites models/global_model.joblib and
  models/scaler.joblib. The dashboard's Live Traffic tab uses the 20-feature
  synthetic demo model, so BEFORE the benchmark run back up the demo models:
    cp models/global_model.joblib models/global_model_demo.joblib
    cp models/scaler.joblib models/scaler_demo.joblib
  After the benchmark, restore them (or re-run `python run_experiments.py`)
  before recording the demo video, so Live Traffic keeps working.
- Report the sample size and per-class counts in Chapter 6 alongside the
  metrics; the numbers are benchmark numbers on a stratified sample, not
  on the full 46M-flow release.
"""
import argparse, glob, os, sys
import pandas as pd

LABEL_CANDIDATES = ("label", "attack", "class", "category", "type")


def find_label(df):
    for c in df.columns:
        if c.strip().lower() in LABEL_CANDIDATES:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", help="CICIoT2023 CSV files (globs allowed)")
    ap.add_argument("--n", type=int, default=20000, help="total sampled rows")
    ap.add_argument("-o", "--out", default="data/ciciot2023_sample.csv")
    ap.add_argument("--chunksize", type=int, default=200000)
    a = ap.parse_args()

    files = []
    for pat in a.csvs:
        files.extend(sorted(glob.glob(pat)))
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        print("No CSV files found. Download from https://www.unb.ca/cic/datasets/iotdataset-2023.html")
        print("and place the per-attack CSVs in data/ciciot2023/ first.")
        return 1

    # Pass 1: count rows per label (streaming, so multi-GB files are fine).
    counts, label_col, total = {}, None, 0
    for f in files:
        for chunk in pd.read_csv(f, usecols=lambda c: c.strip().lower() in LABEL_CANDIDATES,
                                 chunksize=a.chunksize, low_memory=False):
            if label_col is None:
                label_col = find_label(chunk)
            if label_col is None:
                print(f"ERROR: no label column in {f}"); return 1
            for lab, n in chunk[label_col].astype(str).str.strip().value_counts().items():
                counts[lab] = counts.get(lab, 0) + int(n)
                total += int(n)
        print(f"counted {f}: {total:,} rows so far")
    print(f"\nTotal rows: {total:,} across {len(counts)} labels")
    for lab, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {lab}: {n:,} ({100*n/total:.1f}%)")
    if len(counts) < 2:
        print("WARNING: only one class found -- add benign + attack files before running experiments.")

    # Stratified target per label, at least 1 row each where possible.
    target = {lab: max(1, round(a.n * n / total)) for lab, n in counts.items()}
    # Fix rounding so the targets sum to exactly a.n (adjust the largest class).
    diff = a.n - sum(target.values())
    if diff:
        biggest = max(target, key=lambda k: counts[k])
        target[biggest] = max(1, target[biggest] + diff)

    # Pass 2: reservoir-style per-label sampling while streaming.
    import numpy as np
    rng = np.random.default_rng(42)
    kept = {lab: [] for lab in counts}
    seen = {lab: 0 for lab in counts}
    for f in files:
        for chunk in pd.read_csv(f, chunksize=a.chunksize, low_memory=False):
            labs = chunk[label_col].astype(str).str.strip()
            for lab, sub in chunk.groupby(labs):
                if lab not in target:
                    continue
                seen[lab] += len(sub)
                # keep each row with probability target/seen-so-far (approx. uniform)
                p = target[lab] / max(seen[lab], 1)
                take = sub[rng.random(len(sub)) < max(p, 0)]
                kept[lab].append(take)
                # trim if we overshot (keeps memory bounded)
                have = sum(len(d) for d in kept[lab])
                if have > target[lab] * 1.2:
                    big = pd.concat(kept[lab], ignore_index=True)
                    kept[lab] = [big.sample(n=target[lab], random_state=42)]

    parts = []
    for lab, dfs in kept.items():
        if not dfs:
            continue
        big = pd.concat(dfs, ignore_index=True)
        if len(big) > target[lab]:
            big = big.sample(n=target[lab], random_state=42)
        parts.append(big)
        print(f"sampled {lab}: {len(big):,} rows")
    sample = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=42)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sample.to_csv(a.out, index=False)
    print(f"\nWrote {len(sample):,} rows x {sample.shape[1]} cols -> {a.out}")
    print("Next:  python run_experiments.py --csv " + a.out)
    print("Remember to back up models/global_model.joblib + scaler.joblib first (see header).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
