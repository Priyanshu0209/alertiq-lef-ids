# Dashboard Upgrade Plan — from "Results Viewer" to "IDS Operations Console"

Goal: a professor opening the dashboard should feel they are using a real
security product (SOC console), see the real dataset, watch detection happen
in real time, and be able to *do* things — not just read static tables.

## Phase 1 — Look & feel like a real product
- Dark SOC theme, custom CSS, sidebar navigation (pages instead of tabs),
  project header with title + authors, KPI cards with deltas.
- System status strip: model version, dataset, API health, last trained.

## Phase 2 — Real-time that is actually real
- **Dataset Replay Live Monitor (main demo feature):** stream REAL
  CICIoT2023 rows from the downloaded dataset as a live feed (labelled
  "replay of real captured traffic"), with start/pause/speed control,
  live charts (flows/sec, attack probability), scrolling alert feed,
  counters (flows analysed, attacks detected, blocked, accuracy so far
  — ground truth is known for replayed rows, so live accuracy is real).
- **Attack Simulator:** buttons (DDoS burst, Port Scan, Brute Force) that
  inject the corresponding real attack rows into the stream; watch the
  alert feed and charts react.
- **Live Training Room:** choose clients/rounds/IID-non-IID and train from
  the UI with a live round-by-round F1 chart and per-client progress —
  federated learning happening in front of the professor.
- **Federated Network View:** animated client → server diagram with
  per-round bytes and each client's data share / class mix (non-IID view).

## Phase 3 — Depth a results page cannot show
- **Dataset Explorer:** browse/search/filter the real dataset, class
  distribution, per-attack samples, feature histograms.
- **Explainability Studio:** click any flow (dataset, replay or pcap) →
  waterfall explanation chart + plain-language "why flagged".
- **PCAP Analyzer:** upload a Wireshark pcap → flows built by
  lef_ids/live_capture.py → scored table (real input, real output).
- **Research Lab:** the 12 advanced experiments as interactive pages —
  poisoning slider (malicious clients 0–2, defence toggle), DP sigma
  slider with the measured trade-off curve, multi-class confusion
  matrix, multi-seed chart, SHAP chart.
- **Reports page:** one-click download of the report PDF, metrics CSVs,
  and the model registry.

## Honesty rules kept
- Replay is labelled replay (real rows, played as a stream) — never
  claimed as live network capture.
- Live interface capture stays optional (needs OS permission).
- Demo/synthetic numbers and CICIoT2023 numbers stay in separate,
  labelled sections.
