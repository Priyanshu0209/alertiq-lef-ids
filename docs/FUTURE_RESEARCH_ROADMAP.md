# LEF-IDS — Future Research Roadmap (Software-Only)

**Status (2026-11-12): ALL items below were implemented and executed.**
Results: `docs/ADVANCED_RESULTS.md`, data: `advanced_results/`. The text
below is kept as the original plan for reference.

Grounded in the project's current state (binary detection, FedAvg, IID/non-IID,
top-10 feature ablation, linear explanations, dashboard + API, CICIoT2023
balanced subset + synthetic demo, single seed 42). Everything below is
software-only — no new hardware needed.

## Tier 1 — Easy, highest viva + paper value
1. **Multi-seed experiments (5 seeds, mean ± std).** Current results are one
   seed. Examiners and reviewers always ask this. Same pipeline, loop seeds,
   report mean ± standard deviation for every model.
2. **Multi-class attack classification.** Currently binary (Benign/Attack).
   Extend to the 7 CICIoT2023 categories (DDoS, DoS, Recon, Web, Brute Force,
   Spoofing, Mirai) with per-class recall and an 8×8 confusion matrix. This
   was the proposal's secondary task — the biggest functional gap left.
3. **Threshold tuning + probability calibration.** Sweep the alert threshold,
   plot FPR vs recall, calibrate probabilities (Platt/isotonic). Lets an
   analyst choose an operating point instead of accepting 0.5.
4. **Explanation stability test.** Explain the same flows with models from
   different rounds/clients and measure agreement of top features. Completes
   RQ4, which is currently only demonstrated, not measured.

## Tier 2 — Medium effort, real research value
5. **Cross-dataset validation on Edge-IIoTset.** Train on CICIoT2023, test on
   Edge-IIoTset (with documented feature/label mapping). Generalisation
   across datasets is the strongest upgrade for a research paper.
6. **FedProx / SCAFFOLD vs FedAvg under non-IID.** Our non-IID penalty was
   small on real data and visible on synthetic data — testing whether
   heterogeneity-aware algorithms change that is a clean research question.
7. **Poisoning robustness.** Add 1–2 malicious clients doing label-flipping;
   measure damage; then defend with coordinate-wise median / Krum
   aggregation. Attack + defence in one experiment — very strong viva topic.
8. **Differential privacy.** Add Gaussian noise to client updates at several
   ε levels and plot the privacy–utility trade-off (F1 vs ε). Directly
   addresses the project's stated privacy limitation.

## Tier 3 — Advanced / publication level
9. **SHAP integration + client-side explanation aggregation (FedXAI style):**
   aggregate SHAP summaries from clients without moving raw flows.
10. **Federated MLP comparison:** a small neural network under FedAvg vs the
    linear model — full accuracy/size/latency/bytes trade-off study.
11. **Live capture module (software):** build flows from the laptop's own
    traffic with Scapy/tshark and score them in the dashboard — closes the
    "live data" question without any IoT hardware.
12. **Concept-drift simulation:** shift attack mix over rounds and test
    continual federated retraining vs a frozen global model.

## Software-engineering upgrades (any time)
Docker image for one-command deployment; automatic report/PDF generation
from results JSON; model version registry in the dashboard.

## Recommended order
Multi-class (2) → Multi-seed (1) → Poisoning + defence (7) → DP (8) →
Cross-dataset (5). After 2 + 1 the IEEE paper can be extended to a full
6-page version; after 7 + 8 it has a genuine security-research contribution.
