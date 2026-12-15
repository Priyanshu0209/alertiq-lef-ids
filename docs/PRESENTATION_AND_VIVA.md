# Presentation Outline (12 slides) + Viva Preparation

1. **Title** — LEF-IDS, Priyanshu Pal and Shristi Pal, MCA Major Project.
2. **Problem** — IoT devices are constrained & distributed; central IDS = privacy + cost; black-box alerts = no trust.
3. **Aim & Objectives** — lightweight + federated + explainable, measured not just claimed.
4. **Literature gap** — FL+XAI exists (FedXAI etc.); missing = joint resource/communication/explanation evaluation under IID vs non-IID.
5. **Architecture** — diagram: clients → FedAvg coordinator → global model → XAI → dashboard/API.
6. **Datasets** — CICIoT2023 primary, Edge-IIoTset secondary; demo run on labelled synthetic data (say this openly).
7. **Method** — SGD logistic, FedAvg (weighted, 2 local epochs), Dirichlet non-IID, train-only scaling, identical test set.
8. **Results table (real benchmark first)** — CICIoT2023, 200,000 real flows: Federated F1 0.9878 vs centralized 0.9882; non-IID 0.9878; only 28 false alarms in 25,000 benign flows. Demo (synthetic) numbers, labelled separately: federated 0.9594 vs centralized 0.9602.
9. **Lightweight evidence (benchmark)** — 1,251 bytes vs RF 1,451,163 bytes; 320-byte updates, 640 bytes/client/round; top-10 features trade-off. (Demo dataset: 1,096 bytes, 336 bytes/client/round.)
10. **Explainability demo** — one flagged flow, SYN-flag contribution; global importance chart.
11. **Limitations** — simulated clients, FL ≠ formal privacy, synthetic demo data, no live capture.
12. **Conclusion & future work** — CICIoT2023 benchmark DONE (F1 0.9878, reproduced on this laptop); future work: multi-class, DP/secure aggregation, Pi deployment.

## Likely viva questions (short answers)
- **Why logistic regression, not deep learning?** Parameters aggregate exactly under FedAvg, model is 1 KB, inference is a dot product, and explanations are exact. DL is future work.
- **Does federated learning guarantee privacy?** No. It avoids pooling raw data, but updates can leak; secure aggregation + differential privacy are needed — stated as limitation.
- **What is FedAvg?** Weighted average of client parameters, weighted by each client's sample count, repeated over rounds.
- **IID vs non-IID?** IID clients see similar label mixes; non-IID (realistic) clients are skewed — here via Dirichlet α=0.5; it cost 0.0019 F1.
- **Why not accuracy only?** Imbalanced data hides minority-class failure; we report macro-F1, per-task recall, FPR, ROC/PR-AUC.
- **Is your explanation SHAP?** For the linear model it's an exact contribution decomposition (x·coef), labelled as such; SHAP is integrated for the tree baseline. Explanations show model reasoning, not causality.
- **What is your contribution, if FL+SHAP already exists?** A reproducible evaluation framework that jointly measures detection, size, latency and communication under controlled partitions — plus a complete working prototype.
- **Why are demo numbers not from CICIoT2023?** The benchmark IS done — CICIoT2023 F1 0.9878 is the headline result, shown first on the console. The synthetic demo numbers (F1 0.9594) are only the anywhere-reproducible live-demo fallback, labelled as demo on the console.
