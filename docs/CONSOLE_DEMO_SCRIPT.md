# Demo Script — LEF-IDS Operations Console (dashboard_pro.py)

Run: `streamlit run dashboard_pro.py` - Fullscreen the browser (F11).
Total: about 6-7 minutes. Keep the old dashboard.py as backup; this console
is the one to show.

## 1. Command Overview (1 min)
"This is the operations console of LEF-IDS. On top are the real benchmark
numbers: on CICIoT2023 - 200,000 real flows - our federated model reaches
F1 0.9878 with a model of only 1,251 bytes, while a Random Forest needs
1.45 MB for nearly the same score. The diagram shows the core idea: raw
data never leaves a client; only small model updates travel."

## 2. Live Monitor + Attack Simulator (2 min) - the main act
"Now live detection. The console replays real CICIoT2023 traffic as a
stream" (press a burst button first) "— I am injecting a real DDoS burst —
now Start." Point at: running accuracy (real, because ground truth is
known), the probability chart spiking, alerts appearing WITH reasons.
"Every alert explains itself — that is the explainability part of the project."

## 3. Live Training Room (1.5 min)
"Next, federated learning itself, live." Choose 5 clients, 8-10 rounds,
Start. "Each round, five sites train on their own data and send a 320-byte
update; FedAvg merges them. Watch the global F1 climb — no raw data moved."

## 4. Explainability Studio (1 min)
Click "Random ATTACK flow". "For any single flow the model shows its
reasoning: these features pushed towards attack, this one towards benign,
and the attack side won." Scroll to global importance + SHAP note.

## 5. Research Lab (1 min)
Open Poisoning: "We also attacked our own system: two of five clients
flipping labels broke FedAvg — false alarms jumped to 4.5%. Median
aggregation defended it back to 1.1%." If asked about privacy, open the
DP tab; about generalisation, the Edge-IIoTset tab (mention the caveat).

## 6. Close (30 sec)
"The same console includes the dataset explorer, a PCAP analyser and all
reports for download. Everything you saw was computed on this laptop from
the real dataset — code, data and results are all in the project folder."

## Honesty guardrails
- The monitor is a REPLAY of real captured flows - say "replay", not
  "live network capture".
- Demo (synthetic) and benchmark (CICIoT2023) numbers stay separate -
  the console labels them; keep the labels in your narration.
