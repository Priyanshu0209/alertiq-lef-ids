# Dataset Guide

## Primary — CICIoT2023
- Source: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Paper: Neto et al., Sensors 2023, DOI 10.3390/s23135941 — 33 attacks, 7 categories, 105 devices.
- Download the CSV files, optionally concatenate them, place in `data/`, run:
  `python run_experiments.py --csv data/ciciot2023.csv`
- Highly imbalanced: rely on macro-F1 / per-class recall, not accuracy alone.

## Secondary — Edge-IIoTset
- Paper: Ferrag et al., IEEE Access 2022, DOI 10.1109/ACCESS.2022.3165809.
- Designed for centralized + federated evaluation; use for cross-dataset validation.

## Optional — ToN_IoT
- UNSW: https://research.unsw.edu.au/projects/toniot-datasets
- Document label mapping and feature compatibility before comparing.

## Leakage rules applied in this project
Identifiers (IPs, flow IDs, timestamps, ports where identifying) are dropped;
scaling/imputation statistics are fitted on the training split only;
stratified held-out test set (25%, seed 42) is identical for every model.
