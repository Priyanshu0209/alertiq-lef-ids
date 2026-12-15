# Lightweight Explainable Federated Intrusion Detection for IoT Networks (LEF-IDS)

### MCA Major Project Report
**Submitted by: Priyanshu Pal and Shristi Pal**

> **Status & honesty declaration.** This report describes a working, tested research
> prototype with **two** complete experimental runs, both produced by the submitted
> code: (1) a **synthetic demonstration run** (20,000 generated flows, Chapter 6)
> that makes the pipeline reproducible anywhere; and (2) a **real benchmark run on
> CICIoT2023** (Chapter 6A): a documented balanced subset of 200,000 real flows
> (100,000 benign + 100,000 attacks across 33 attack labels, seed 42, prepared by
> `prepare_ciciot2023.py` from the official CIC release files Merged01.csv and
> BenignTraffic.pcap.csv, via the Hugging Face mirror bencorn/CIC-IoT-2023).
> No result in this report is invented: every number is taken from
> `results/metrics.csv` (demo) or `real_run/results/metrics.csv` (benchmark).

---

## Abstract
IoT networks contain large numbers of resource-constrained, distributed devices
and are exposed to attacks such as DDoS, reconnaissance, brute force, spoofing
and botnet activity. Centralised intrusion detection requires sensitive traffic
to be pooled in one place, heavy models are costly at the edge, and unexplained
alerts are hard for analysts to trust. LEF-IDS addresses these three problems
together: multiple simulated IoT clients train a compact logistic model on their
own flow records; a coordinator aggregates the model parameters using weighted
Federated Averaging (FedAvg) without collecting raw training records; and each
prediction is accompanied by a feature-level explanation. In the demonstration
run, the federated model retained essentially the detection quality of the
centralised model (F1 0.9594 vs 0.9602) while the deployed model occupied
1,096 bytes — about 2,450 times smaller than the Random Forest reference
(2,687,110 bytes) — and each client communicated only 336 bytes per round.
Non-IID client data produced a small, measurable degradation (F1 0.9575),
and halving the feature set cost 0.0046 F1 while halving communication.
On the real CICIoT2023 benchmark subset (200,000 flows, Chapter 6A) the
federated model scored F1 0.9878 against the centralised model's 0.9882,
with only 28 false positives in 25,000 benign test flows.

## Chapter 1 — Introduction
1.1 Background: IoT growth, constrained devices, and the attack surface.
1.2 Problem statement: privacy exposure of centralised collection, cost of
complex models on edge hardware, and the trust problem of black-box alerts.
1.3 Aim: a compact, collaboratively trained, explainable IDS for IoT flow data.
1.4 Objectives: (i) flow-based detection workflow; (ii) lightweight binary
detector; (iii) simulated multi-client federated training with FedAvg;
(iv) IID vs non-IID evaluation; (v) per-flow explanations; (vi) measurement of
detection, resource and communication costs under one protocol.
1.5 Scope: flow records from datasets; simulated clients on one machine;
alerting and reporting only (no automatic blocking).

## Chapter 2 — Literature Review (summary)
Prior work already combines federated learning, IoT IDS and explainability, so
this project does not claim that combination as new. Key sources: Neto et al.
(2023), CICIoT2023 benchmark, Sensors, DOI 10.3390/s23135941; Ferrag et al.
(2022), Edge-IIoTset, IEEE Access, DOI 10.1109/ACCESS.2022.3165809; Kalakoti,
Nõmm & Bahsi (2025), FedXAI, Computer Networks, DOI 10.1016/j.comnet.2025.111479;
Fatema et al. (2025), Federated XAI IDS with SHAP, Future Internet,
DOI 10.3390/fi17060234; Lee & Lee (2025), lightweight FL IDS for IIoT, ICT
Express 11, 690–695; Alsaleh et al. (2025), heterogeneity-aware semi-decentralised
lightweight IDS, Sensors, DOI 10.3390/s25041039; Hossain et al. (2025),
SHAP-based federated knowledge distillation, Complex & Intelligent Systems,
DOI 10.1007/s40747-025-02001-9; Sahoo et al., Choir-IDS (fidelity-calibrated
explainable federated IDS). **Gap addressed:** a reproducible, resource-aware
comparison — the literature rarely reports model size, latency and communication
bytes alongside detection metrics under controlled IID/non-IID partitions.
A documented protocol for extending this review to 100+ papers (search,
deduplication, screening, extraction matrix) is part of the project method;
this report does not claim that 100 full texts have been reviewed.

## Chapter 3 — System Design
Architecture (flow): IoT traffic / benchmark CSV → client-local preprocessing →
lightweight local training → parameter updates → federated coordinator
(weighted FedAvg) → global model → inference → XAI explanation → dashboard/API.
Components: data sources; client nodes 1…N; federated coordinator; detection
engine; explainability module; Streamlit dashboard and FastAPI service.
Design choices: SGD logistic regression as the federated model because its
parameters (one coefficient per feature + intercept) aggregate exactly by
weighted averaging, are tiny to transmit, and admit exact explanations;
Random Forest retained only as a centralised reference for the cost comparison.

## Chapter 4 — Implementation
Implemented in Python (scikit-learn, pandas, NumPy, Matplotlib; FastAPI and
Streamlit for service/dashboard; SHAP supported optionally for tree models).
Modules (proposal §11): data ingestion & validation (`lef_ids/data.py`);
preprocessing with train-only scaling and leakage-field removal; client
simulator with IID shuffling and Dirichlet (α=0.5) label-skew non-IID
partitioning (`lef_ids/federated.py`); local trainer; FedAvg coordinator
(2 local epochs/round, sample-weighted averaging of coefficients and
intercept); detection API (`lef_ids/api.py`, `/health`, `/predict`);
explainability service (`lef_ids/explain.py`); dashboard (`dashboard.py`);
experiment manager writing versioned JSON/CSV results with seed and config.
Four automated tests cover data generation, both partition modes, FedAvg
training and explanation output (`tests/test_lef_ids.py`, all passing).

## Chapter 5 — Methodology
Binary task: Benign vs Attack (attack categories retained for breakdown:
DDoS, DoS, Recon, BruteForce, Spoofing, Mirai). Stratified 75/25 train/test
split, seed 42, identical test set for every model. Scaler fitted on training
data only. Experiments: centralised logistic; centralised Random Forest;
local-only (mean of 5 clients); federated IID and non-IID (5 clients,
10 rounds); federated with 3 and 10 clients; federated with top-10 features.
Metrics: accuracy, precision, attack recall, F1, macro-F1, false-positive
rate, ROC-AUC, PR-AUC, confusion matrix, serialised model size, per-sample
inference latency, and communication bytes (parameters × 8 bytes × 2
directions). Research questions RQ1–RQ5 and hypotheses H1 (compact federated
model trades a small amount of detection quality for a large footprint
reduction) and H2 (non-IID degrades/destabilises performance) follow the proposal.

## Chapter 6 — Results and Discussion (synthetic demonstration run, n=20,000; 45.1% attack)

| Model | Acc | Prec | Recall | F1 | Macro-F1 | FPR | ROC-AUC | Size (bytes) |
|---|---|---|---|---|---|---|---|---|
| Centralized Logistic | 0.9648 | 0.9801 | 0.9410 | 0.9602 | 0.9643 | 0.0157 | 0.9885 | 1,096 |
| Centralized Random Forest | 0.9614 | 0.9872 | 0.9264 | 0.9559 | 0.9608 | 0.0098 | 0.9873 | 2,687,110 |
| Local-only (avg, 5 clients) | 0.9622 | 0.9796 | 0.9357 | 0.9572 | 0.9617 | 0.0160 | 0.9871 | 1,096 |
| **Federated IID (5 clients)** | **0.9642** | **0.9824** | **0.9375** | **0.9594** | **0.9637** | **0.0138** | **0.9885** | **1,096** |
| Federated non-IID (5 clients) | 0.9626 | 0.9818 | 0.9344 | 0.9575 | 0.9621 | 0.0142 | 0.9882 | 1,096 |
| Federated IID (3 clients) | 0.9628 | 0.9809 | 0.9357 | 0.9578 | 0.9623 | 0.0149 | 0.9885 | 1,096 |
| Federated IID (10 clients) | 0.9642 | 0.9828 | 0.9371 | 0.9594 | 0.9637 | 0.0135 | 0.9886 | 1,096 |
| Federated IID, top-10 features | 0.9602 | 0.9795 | 0.9313 | 0.9548 | 0.9596 | 0.0160 | 0.9880 | 1,016 |

Discussion: **RQ1/H1 supported** — federated training lost only 0.0008 F1
against the identical centralised model, and the linear model matched/beats
the Random Forest at ~1/2450 of its size. **RQ2/H2 supported, effect small
on this data** — non-IID cost 0.0019 F1. **RQ3** — top-10 features cost
0.0046 F1, saved 80 bytes of model and ~48% of communication (8,800 vs
16,800 bytes total). **RQ5** — communication is 336 bytes per client per
round for 20 features; total 16.8 KB for the full 5-client, 10-round run.
**RQ4 / explainability** — global importance is dominated by `syn_flag_count`
(|coef| 6.22) and `rst_flag_count` (4.27), consistent with SYN-flood style
attacks; sample per-flow explanations (`results/sample_explanations.json`)
show, e.g., a Recon flow flagged mainly on SYN-flag contribution. Federated
confusion matrix (IID): TN 2706, FP 38, FN 141, TP 2115. Plots:
`results/plots/f1_comparison.png`, `confusion_matrix_federated.png`,
`feature_importance.png`.

## Chapter 6A — Results on Real Data: CICIoT2023 (balanced 200,000-flow subset, 39 features)

| Model | Acc | Prec | Recall | F1 | Macro-F1 | FPR | ROC-AUC | Size (bytes) |
|---|---|---|---|---|---|---|---|---|
| Centralized Logistic | 0.9883 | 0.9993 | 0.9773 | 0.9882 | 0.9883 | 0.0006 | 0.9930 | 1,251 |
| Centralized Random Forest | 0.9910 | 0.9999 | 0.9821 | 0.9909 | 0.9910 | 0.0001 | 0.9963 | 1,451,163 |
| Local-only (avg, 5 clients) | 0.9880 | 0.9987 | 0.9773 | 0.9879 | 0.9880 | 0.0013 | 0.9931 | 1,251 |
| **Federated IID (5 clients)** | **0.9879** | **0.9989** | **0.9770** | **0.9878** | **0.9879** | **0.0011** | **0.9916** | **1,251** |
| Federated non-IID (5 clients) | 0.9879 | 0.9988 | 0.9770 | 0.9878 | 0.9879 | 0.0012 | 0.9920 | 1,251 |
| Federated IID (3 clients) | 0.9878 | 0.9984 | 0.9771 | 0.9876 | 0.9878 | 0.0016 | 0.9918 | 1,251 |
| Federated IID (10 clients) | 0.9883 | 0.9998 | 0.9768 | 0.9882 | 0.9883 | 0.0002 | 0.9928 | 1,251 |
| Federated IID, top-10 features | 0.9883 | 1.0000 | 0.9767 | 0.9882 | 0.9883 | 0.0000 | 0.9928 | 1,016 |

Discussion: on real benchmark data the federated model again matches the
centralised model (F1 0.9878 vs 0.9882) and stays within 0.0031 of the Random
Forest while being ~1,160× smaller (1,251 vs 1,451,163 bytes). Communication
is 640 bytes per client per round (39 features). Federated confusion matrix
(IID): TN 24,972, FP 28, FN 575, TP 24,425 — only 28 false alarms in 25,000
benign test flows. On this balanced real subset the non-IID penalty was
negligible (F1 identical to IID), refining H2: the penalty observed on the
synthetic data does not automatically generalise; this is reported as found,
not adjusted. The top-10-feature model matched the full model (F1 0.9882,
FPR 0.0000), a stronger feature-reduction result than on synthetic data.
Global importance on real data is led by `Number` (packets per flow, |coef|
4.49), `rst_flag_number` (1.54), `Tot sum` (1.53), `Variance` (1.33) and
`ack_flag_number` (1.25). Caveat: the benchmark subset is balanced by
sampling, whereas the full corpus is attack-dominated; results describe the
subset, and per-attack-label recall for rare web attacks (some with <15
test flows) should be read from the multi-class extension in future work.
Full outputs: `real_run/results/` (metrics, plots, explanations).

## Chapter 7 — Limitations, Privacy and Security Considerations
The CICIoT2023 run uses a balanced 200k subset, not the full 46M-flow corpus; clients are
simulated on one machine; federated learning alone gives no formal privacy
guarantee — model updates can leak information, and production deployment
needs secure aggregation, differential privacy, authenticated encrypted
transport and robust (poisoning-resistant) aggregation; explanations describe
the model, not causality, and are not proof an alert is correct; no live
capture, blocking, or physical edge-device measurement was performed.

## Chapter 8 — Conclusion and Future Work
LEF-IDS meets its objectives: a complete, tested, reproducible prototype that
trains collaboratively without pooling raw records, stays demonstrably
lightweight, and explains its alerts. Future work: benchmark runs on
CICIoT2023 and Edge-IIoTset with multiple seeds; multi-class attack
classification; SHAP aggregation across clients; differential privacy and
secure aggregation; Raspberry Pi latency/energy measurement; live capture.

## References
1. Neto, E.C.P. et al. (2023). CICIoT2023. Sensors 23(13), 5941. DOI 10.3390/s23135941.
2. Ferrag, M.A. et al. (2022). Edge-IIoTset. IEEE Access 10, 40281–40306. DOI 10.1109/ACCESS.2022.3165809.
3. Kalakoti, R., Nõmm, S., & Bahsi, H. (2025). FedXAI. Computer Networks 270, 111479. DOI 10.1016/j.comnet.2025.111479.
4. Fatema, K. et al. (2025). Federated XAI IDS. Future Internet 17(6), 234. DOI 10.3390/fi17060234.
5. Lee, S.-J., & Lee, I.-G. (2025). Lightweight federated learning-based IDS for IIoT. ICT Express 11, 690–695.
6. Alsaleh, S. et al. (2025). Heterogeneity-aware semi-decentralized lightweight IDS. Sensors 25(4), 1039. DOI 10.3390/s25041039.
7. Hossain, M.A., Saif, S., & Islam, M.S. (2025). Federated IoT botnet detection using SHAP-based knowledge distillation. Complex & Intelligent Systems. DOI 10.1007/s40747-025-02001-9.
8. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg). AISTATS.
9. Lundberg, S.M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS.
10. Moustafa, N. (2021). Network TON_IoT datasets. Sustainable Cities and Society 72, 102994.

## Appendix A — Test Cases
| ID | Test | Expected | Result |
|---|---|---|---|
| TC1 | Synthetic generator shape/labels | 500×20, both classes | Pass |
| TC2 | IID partition coverage | All 500 rows assigned once | Pass |
| TC3 | Non-IID partition coverage | All 500 rows assigned | Pass |
| TC4 | FedAvg + explanation | Model predicts; 5 explanations; comm > 0 | Pass |
Automated run: `pytest tests/ -q` → 4 passed.

## Appendix B — How to reproduce
`pip install -r requirements.txt` → `python run_experiments.py` →
see `results/metrics.csv`, plots, sample explanations; dashboard via
`streamlit run dashboard.py`; API via `uvicorn lef_ids.api:app --port 8000`.
For benchmark numbers: `python run_experiments.py --csv data/<ciciot2023>.csv`
and replace the Chapter 6 table, stating dataset version and date.

# Chapter 12 — Advanced Extensions (Implemented After the Main Study)

All twelve roadmap items were implemented in software and executed; full
tables, plots and per-experiment limitations are in
`docs/ADVANCED_RESULTS.md` (data in `advanced_results/`).

- **Multi-class classification (CICIoT2023, 8 classes):** federated
  multinomial macro-F1 0.5835 vs centralized 0.5204; Mirai and DoS are
  recognised well (recall 0.995 / 0.866), while Web-based (only 361 flows
  exist in the source file) is never predicted — a data-scarcity limit,
  reported as found.
- **Multi-seed reliability (5 seeds):** CICIoT2023 federated F1
  0.9876 ± 0.0005, centralized 0.9880 ± 0.0004; synthetic federated
  0.9585 ± 0.0017. The headline results are stable, not a lucky seed.
- **Threshold & calibration:** best-F1 threshold 0.35 (F1 unchanged at
  0.9878); no threshold reaches FPR ≤ 0.1% (floor ≈ 0.104% — about 26
  benign flows are scored > 0.999). Brier 0.0115, ECE 0.0053.
- **Explanation stability:** across training seeds, coefficient rankings
  correlate at Spearman 0.91–0.95; the same top-1 reason is produced for
  97.7% of 300 attack flows.
- **Poisoning & defence (label flipping, CICIoT2023 100k):** with 2 of 5
  clients malicious, FedAvg degrades to F1 0.9670 / FPR 4.53%;
  coordinate-wise median aggregation recovers F1 0.9832 / FPR 1.14%;
  Krum performed worse than median here (FPR 7.03%).
- **Differential privacy (update noise):** F1 is unchanged up to
  σ = 0.1, then falls to 0.9856 (σ = 0.25) and 0.9368 (σ = 0.5). Noise
  mechanism implemented and measured; formal (ε, δ) accounting is not
  claimed.
- **FedProx vs FedAvg (non-IID):** μ ∈ {0.01, 0.1, 1.0} changed final F1
  by at most 0.0008 on this dataset — no practical benefit found here.
- **Cross-dataset (Edge-IIoTset):** the same pipeline trains and
  separates the mirror's preprocessed test split perfectly (F1 1.0);
  this evidences portability, and the perfect score is attributed to
  near-separable preprocessed features, not real-world accuracy.
- **SHAP + federated explanation aggregation:** client-side SHAP
  summaries aggregated at the server reproduce the global SHAP ranking
  at Spearman 0.9968 with 10/10 top-10 overlap — explanations without
  moving raw flows.
- **Federated MLP vs linear:** identical F1 (0.9882) on a 60k subset,
  but the MLP is ~39× larger (49,357 vs 1,251 bytes) and uses ~26× the
  communication — quantitative support for the lightweight design.
- **Live capture module:** `lef_ids/live_capture.py` builds flows from
  pcaps (Scapy); structural self-test passed (61 flows from a generated
  pcap). Live interface capture needs OS capture permission.
- **Concept drift (simulation):** as attacks drift towards benign-like
  rates, a frozen model's F1 slips (0.9428 → 0.9298) while per-window
  retraining reaches 0.9758 by window 5.

Packaging: a Dockerfile and a model registry (`models/registry.json`)
were added; advanced results regenerate with
`python generate_advanced_report.py`.
