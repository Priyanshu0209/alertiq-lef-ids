# LEF-IDS — Extensions: "Apply all suggestions" (Tier 1 + Tier 2 security)

Date: 2026-11-12. Source data: real CICIoT2023 balanced 200k CSV already in
`data/ciciot2023_balanced_200k.csv`. Nothing in `results/`, `real_run/`,
`models/`, the report or `ieee_docs/` was touched — all new work lives here.

## Files
- `run_tier1.py` — multi-seed, multi-class, threshold/calibration, explanation stability
- `run_tier2.py` — poisoning attack + median defence, differential-privacy noise
- `results_tier1.json`, `results_tier2.json` — full numbers (re-run with
  `./venv/bin/python extensions_tier1/run_tier1.py` / `run_tier2.py` from the project root)

## Verified results

### 1. Multi-seed (seeds 42, 1, 2, 3, 4), binary, real CICIoT2023
| Model | F1 mean ± std | Macro-F1 | FPR mean |
|---|---|---|---|
| Centralized logistic | 0.9877 ± 0.0006 | 0.9878 ± 0.0006 | 0.0008 |
| Federated IID | **0.9878 ± 0.0005** | 0.9880 ± 0.0005 | 0.0003 |
| Federated non-IID | 0.9876 ± 0.0006 | 0.9878 ± 0.0006 | 0.0007 |
Result is stable across seeds — the single-seed F1 0.9878 was not a fluke.

### 2. Multi-class (8 classes: Benign + DDoS, DoS, Recon, BruteForce, Spoofing, Mirai, Web)
- Centralized macro-F1 **0.4417**; Federated IID macro-F1 **0.4469**.
- Per-class recall (federated): Benign 1.00, DDoS 0.936, Mirai 0.992, DoS 0.282,
  Recon 0.220, Spoofing 0.0, BruteForce 0.0, Web 0.0.
- Honest reading: the linear model separates Benign/DDoS/Mirai well but cannot
  tell the rarer/confusable attacks apart. Web has only 52 rows and BruteForce
  29 rows in the 200k subset (test support 13 and 7), so their 0.0 recall is
  partly a data problem, not just a model problem. A paper claiming multi-class
  needs either more data for rare classes, merged classes, or a stronger model
  (Random Forest / MLP) — not this linear result alone.

### 3. Threshold tuning + calibration (federated IID, seed 42)
- Best threshold 0.35: F1 0.9878, recall 0.9771, FPR 0.0012 — identical F1 to
  threshold 0.50 (F1 0.9878, FPR 0.0011). Tuning adds nothing on this data;
  probabilities are already extreme.
- Platt calibration: Brier score 0.0111 before → 0.0111 after. Already calibrated.

### 4. Explanation stability
- Mean top-5 Jaccard (global vs each local client model, 30 highest-probability
  attack flows): **0.6125** (mean overlap 3.65/5 features). Moderately stable —
  report as measured, not as "explanations are stable".

### 7. Poisoning attack + defence (5 clients, 10 rounds, seed 42)
- Baseline F1 0.9878, FPR 0.0011.
- 1 label-flipping client, mean aggregation: F1 **0.9881** — no damage (one
  client in five is diluted away).
- 2 label-flipping clients, mean aggregation: F1 **0.9682**, FPR jumps to
  **0.0410** — real damage, mostly false positives.
- Median aggregation (defence): 1 malicious → F1 0.9883; **2 malicious → F1
  0.9877, FPR 0.0010** — fully restores the baseline. This is the strongest
  new viva result.

### 8. Differential privacy (Gaussian noise on client updates)
- sigma 0.01 / 0.05 / 0.1 / 0.2 → F1 0.9878 / 0.9877 / 0.9877 / 0.9877.
  Noise up to 0.2 costs nothing here — but **no formal (epsilon, delta) is
  computed**, so this is a noise-robustness result, not a privacy guarantee.

## NOT done (needs a decision / download / install)
5. **Edge-IIoTset cross-dataset** — dataset not downloaded; different feature
   set (61 features) needs a documented mapping before train-on-CICIoT2023 /
   test-on-Edge-IIoTset can run.
6. **FedProx vs FedAvg** — needs a proximal term in local training; sklearn's
   SGDClassifier has no such option, so it needs a custom gradient loop.
9. **Real SHAP** — `shap` is not installed in the project venv; `explain.py`
   already has a TreeExplainer stub for the Random Forest model.
10. **Federated MLP** — feasible (MLPClassifier supports partial_fit; FedAvg
    over its coef/intercept lists), not yet implemented.
11. **Live capture (Scapy/tshark)** — `scapy` not installed; needs root/sudo
    and packet capture on the laptop, cannot be tested in this VM.
12. **Concept drift** — simulation design only (shift attack mix over rounds,
    compare frozen vs continually retrained global model).
