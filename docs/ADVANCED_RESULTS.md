# LEF-IDS — Advanced Extensions: Results

All experiments below were actually executed on this codebase. Datasets, subsets and limitations are stated per experiment; synthetic-data items are labelled as simulations.

## 1. Multi-Class Attack Classification (CICIoT2023)

Classes: Benign, Brute Force, DDoS, DoS, Mirai, Recon, Spoofing, Web-based. Counts: {'Benign': 12000, 'Brute Force': 204, 'DDoS': 12000, 'DoS': 12000, 'Mirai': 12000, 'Recon': 10562, 'Spoofing': 7328, 'Web-based': 361}.

- Centralized multinomial: accuracy **0.6995**, macro-F1 **0.5204**
- Federated multinomial (FedAvg): accuracy **0.739**, macro-F1 **0.5835**
- Federated per-class recall: {'Benign': 0.7213, 'Brute Force': 0.1765, 'DDoS': 0.6457, 'DoS': 0.866, 'Mirai': 0.9953, 'Recon': 0.6024, 'Spoofing': 0.542, 'Web-based': 0.0}


## 2. Multi-Seed Reliability (5 seeds)

- ciciot2023_200k: centralized F1 0.988 ± 0.0004, federated F1 0.9876 ± 0.0005
- synthetic_demo: centralized F1 0.9591 ± 0.0017, federated F1 0.9585 ± 0.0017


## 3. Threshold Tuning & Calibration (CICIoT2023, federated)

- Best-F1 threshold **0.35** (F1 0.9878, FPR 0.0012, recall 0.9771) vs default 0.5
- Threshold for FPR ≤ 0.1%: None (recall None)
- Brier score 0.01154, expected calibration error 0.00534


## 4. Explanation Stability

- Global coefficient Spearman (seed pairs): {'1 vs 42': 0.9056, '1 vs 7': 0.9522, '7 vs 42': 0.9208}
- Top-10 feature Jaccard: {'1 vs 42': 0.8182, '1 vs 7': 0.8182, '7 vs 42': 1.0}
- Same top-1 reason on 300 attack flows: **0.9767** of flows; mean per-flow top-5 Jaccard 0.8451


## 5. Poisoning Attack & Robust Aggregation

- clean_fedavg: F1 0.9883, FPR 8e-05, recall 0.9769
- flip_1_of_5_fedavg: F1 0.988, FPR 0.00088, recall 0.9772
- flip_2_of_5_fedavg: F1 0.967, FPR 0.04531, recall 0.9785
- flip_2_of_5_median: F1 0.9832, FPR 0.01137, recall 0.9779
- flip_2_of_5_krum: F1 0.9557, FPR 0.07029, recall 0.9794

Label-flipping: malicious clients train on inverted labels every round. CICIoT2023 100k subset, IID, 10 rounds.


## 6. Differential Privacy (update noise)

- sigma_0.0: F1 0.9883, FPR 8e-05
- sigma_0.001: F1 0.9883, FPR 8e-05
- sigma_0.005: F1 0.9883, FPR 8e-05
- sigma_0.01: F1 0.9883, FPR 8e-05
- sigma_0.02: F1 0.9883, FPR 8e-05
- sigma_0.05: F1 0.9883, FPR 8e-05
- sigma_0.1: F1 0.9883, FPR 8e-05
- sigma_0.25: F1 0.9856, FPR 0.00632
- sigma_0.5: F1 0.9368, FPR 0.08294

Gaussian noise added to the aggregated update each round after clipping the update norm to 1.0. sigma is the noise multiplier; formal epsilon accounting (RDP/moments accountant) is NOT performed, so no (epsilon, delta)-DP claim is made.


## 7. FedProx vs FedAvg (non-IID)

- mu=0.0: final F1 0.985, first round ≥0.98: 5
- mu=0.01: final F1 0.985, first round ≥0.98: 5
- mu=0.1: final F1 0.9849, first round ≥0.98: 5
- mu=1.0: final F1 0.9842, first round ≥0.98: 6

Full-batch GD local solver (mu=0 equals FedAvg with this solver); non-IID Dirichlet alpha=0.5 partition of a 60k CICIoT2023 subset.


## 8. Cross-Dataset Validation — Edge-IIoTset

- File: test.csv, rows used 300000, attack share 0.2868
- Centralized F1 **1.0**, Federated F1 **1.0** (FPR 0.0)

Same LEF-IDS pipeline (preprocessing, FedAvg logistic, metrics) trained and tested on Edge-IIoTset: method-level cross-dataset validation. It is NOT zero-shot transfer - the two datasets share no common feature schema. CAUTION: both models separate this mirror's preprocessed test split perfectly (F1 1.0). Perfect scores on the ML-EdgeIIoT preprocessed features are commonly reported and indicate near-separable/leakage-prone features in the preprocessed release, so this result evidences pipeline portability, not real-world accuracy.


## 9. SHAP & Federated Explanation Aggregation

- SHAP vs |coefficient| ranking Spearman: 0.7597
- Federated-aggregated SHAP vs global SHAP Spearman: **0.9968**, top-10 overlap 10/10
- Global top-10 (SHAP): Number, ack_flag_number, Std, HTTPS, Max, syn_flag_number, Tot sum, Variance, rst_flag_number, UDP


## 10. Federated MLP vs Linear

- MLP (32 hidden): F1 **0.9882**, 1313 parameters, model 49357 bytes, comm 840320 bytes
- Linear: F1 **0.9882**, model 1251 bytes, comm 32000 bytes


## 11. Live Capture Module — Self-Test

- Flows detected in test pcap: 61 (benign-like 1, SYN-only 60)
- Benign flow attack probability 0.0537; SYN-flood flows mean 0.0441; self-test passed: **True**


## 12. Concept Drift Simulation (synthetic)

| Window | Attack share | Frozen F1 | Retrained F1 |
|---|---|---|---|
| 0 | 0.3 | 0.9428 | 0.9428 |
| 1 | 0.34 | 0.9475 | 0.9466 |
| 2 | 0.38 | 0.9395 | 0.9491 |
| 3 | 0.42 | 0.9304 | 0.9467 |
| 4 | 0.46 | 0.941 | 0.9675 |
| 5 | 0.5 | 0.9298 | 0.9758 |

SIMULATION on synthetic demo data: attack flows' rate features shift -0.25 (log space) per window towards benign-like rates and attack share rises 30%->50%. Frozen = window-0 model never updated; continual = model retrained on each window's own training data (6 FedAvg rounds).
