# Viva Prep — The Professor's Hard Questions (with honest answers)

Speak the short English answer; the note after it is for your understanding.

## Q1. Where exactly have you used AI / ML in this project?
**Answer:** "Machine learning is the detection engine. A logistic-regression
model is trained with federated learning (FedAvg) on network-flow features
and classifies every flow as benign or attack with a probability. The AI
part also includes explainability: for every alert the system shows which
features pushed the decision, and we validated SHAP-based explanations."
*Note: ML = model + training; XAI = explanations. No rule-based if-else
anywhere in detection.*

## Q2. How do you know the model is correct? How was it validated?
**Answer:** "Four ways. One, a held-out test set — 25% of the 200,000 flows
were never trained on; F1 there is 0.9878 and only 28 of 25,000 benign
flows were falsely flagged. Two, baselines: a centralized model scores
0.9882 and a Random Forest 0.9909, so the federated model is compared, not
just claimed. Three, stability: across 5 random seeds the F1 is
0.9876 ± 0.0005. Four, the same pipeline was run on a second dataset,
Edge-IIoTset. All numbers reproduce — you saw them reproduced on this
laptop today."

## Q3. Is the Live Monitoring real? Is it real-time?
**Answer (say this exactly, it is the truth):** "The traffic is real
captured traffic from CICIoT2023, replayed as a stream. The scoring is
genuinely live: each flow is classified by the trained model at that
moment, with its probability, explanation and the running accuracy
computed against the true labels. What it is not is a live network tap —
this laptop is not connected to an IoT network. Replay-based evaluation
is the standard way IDS systems are benchmarked. And captures can also
come in as Wireshark files — the PCAP Analyzer page scores those."
*Inference latency is ~0.0001 ms per flow on this laptop, so detection
itself is real-time capable; only the traffic source is a recording.*

## Q4. Is the Live Training Room real, or a video/animation?
**Answer:** "It is real training. When I press Start, five clients
actually train on their partitions of the real dataset, send only their
coefficients — 320 bytes per update — and the server averages them with
FedAvg. The F1 after each round is measured on held-out test data. The
one simulation aspect: the five clients are processes on one machine
instead of five physical gateways; the protocol and maths are identical."

## Q5. Then what in this project is simulated?
**Answer:** "Only the placement of the clients — one machine instead of
five devices — and the concept-drift study, which is labelled a
simulation. The data, training, detection, explanations and all reported
metrics are real computations on a real benchmark dataset."

## Q6. Where and when would this be used in real life?
**Answer:** "Wherever many edge networks produce traffic that cannot be
centralised: smart-home gateways, industrial IoT plants, hospital device
networks, smart-city sensors. The 1.25 KB model runs on the gateway
itself; sites jointly improve one model without exposing their raw
traffic — for privacy and bandwidth reasons. In operation it would score
flows continuously and be re-trained in federated rounds periodically,
for example nightly."

## Q7. Why federated? Why not collect all data in one place?
**Answer:** "Privacy and bandwidth. Raw traffic can contain sensitive
behavioural data. Our full training exchanged 640 bytes per client per
round — less than one photo — and reached within 0.0004 F1 of the
centralized model. That trade-off is measured in our results, not assumed."

## Q8. Why logistic regression? Why not deep learning?
**Answer:** "We tested that. A federated MLP reached the same F1, 0.9882,
but is 39 times larger and uses 26 times more communication. For an IoT
gateway, the linear model wins on size, latency and explainability —
its explanations are exact, not approximations."

## Q9. Can it detect a completely new (zero-day) attack?
**Answer (honest):** "Not reliably — it is a supervised model; it detects
patterns similar to its training attacks. Our drift experiment shows
performance degrades as attacks change, and periodic federated
retraining is the mitigation we demonstrate. Anomaly-based zero-day
detection is future work, stated in the report."

## Q10. What are the limitations? (Professors respect this answer)
**Answer:** "Clients are simulated on one machine; the benchmark is a
balanced 200,000-flow subset, not the full 46M-flow corpus; privacy is
architectural — we measured a differential-privacy noise mechanism but
do not claim a formal epsilon guarantee; and rare classes like Web-based
attacks have too few samples in the source data — our multi-class recall
there is zero, and we report that openly."

## One-line summary if he asks "so what is actually new here?"
"A complete, working, explainable federated IDS whose every claim —
accuracy, size, communication cost, robustness to poisoning, privacy
trade-off — is backed by an experiment we actually ran, on real data,
reproducibly, on this laptop."
