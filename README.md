# LEF-IDS — Lightweight Explainable Federated Intrusion Detection for IoT Networks

**MCA Major Project — Priyanshu Pal & Shristi Pal**
A working research prototype: simulated IoT clients train a compact logistic
model locally, a coordinator aggregates updates with **FedAvg** (raw traffic
records never leave the client in the training protocol), and every alert
comes with a **feature-level explanation**.

## Quick start
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python run_experiments.py          # synthetic demo data, full experiment suite
python -m pytest tests/ -q         # 4 tests
streamlit run dashboard.py         # analyst dashboard
uvicorn lef_ids.api:app --port 8000   # detection API  (POST /predict, GET /health)
```

## Use a real benchmark (required for final submission numbers)
Download CICIoT2023 CSVs (https://www.unb.ca/cic/datasets/iotdataset-2023.html),
merge/place one CSV in `data/`, then:
```bash
python run_experiments.py --csv data/<your-file>.csv
```
The loader auto-detects the label column, drops identifier/leakage fields,
keeps only numeric flow features, and uses the identical protocol.

## What is implemented (all modules from the proposal, §11)
| Module | File |
|---|---|
| Data ingestion & validation | `lef_ids/data.py` (`load_csv`, synthetic generator) |
| Preprocessing (train-only scaling, leakage removal) | `run_experiments.py`, `lef_ids/data.py` |
| Client simulator — IID & non-IID (Dirichlet label-skew) | `lef_ids/federated.py::partition` |
| Local ML trainer (SGD logistic) | `lef_ids/federated.py` |
| Federated coordinator (weighted FedAvg) | `lef_ids/federated.py::fedavg_train` |
| Detection service (FastAPI `/predict`) | `lef_ids/api.py` |
| XAI service (exact linear contributions + optional SHAP) | `lef_ids/explain.py` |
| Dashboard & reports (Streamlit, plots, metrics) | `dashboard.py`, `results/` |
| Experiment manager (seed, config, results JSON/CSV) | `run_experiments.py` |

## Results (synthetic demo run — see disclaimer)
Full table: `results/metrics.csv`. Headline: Federated IID F1 **0.9594** vs
centralized logistic **0.9602**, with a **1,096-byte** model vs Random Forest's
**2,687,110 bytes**, and **336 bytes/client/round** communication.
Non-IID F1 **0.9575** (small drop, as hypothesised). Top-10-features F1 **0.9548**
at roughly half the communication cost.

> ⚠️ **Honesty note:** the shipped run uses clearly-labelled *synthetic* demo
> data so the pipeline runs anywhere. These numbers demonstrate the system and
> protocol — they are **not** benchmark results. Re-run with CICIoT2023 /
> Edge-IIoTset before quoting results in the final university submission.

## Limitations
Simulated clients on one machine (not distributed deployment); federated
learning alone is not a formal privacy guarantee (no secure aggregation /
differential privacy yet); explanations show model reasoning, not causality;
no live packet capture or blocking. See the final report, Ch. 7.
