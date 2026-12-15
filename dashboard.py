"""LEF-IDS Analyst Dashboard (Streamlit) — demo-ready UI.

Run:  streamlit run dashboard.py
Tabs:
  1. Overview          - headline metrics, model comparison, charts
  2. Live Traffic Demo - simulated live IoT traffic flowing through the trained
                         global model: watch predictions + alerts appear in
                         real time, click an alert to see WHY it was flagged
  3. How Data Flows    - architecture / data-flow diagram + step-by-step story
  4. Explanations      - sample per-flow explanations from the experiment run
"""
import json, os, time
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LEF-IDS Dashboard", layout="wide", page_icon="🛡️")
st.title("🛡️ LEF-IDS — Lightweight Explainable Federated IoT IDS")
st.caption("MCA Major Project demo • Simulated federated clients on one machine • "
           "Raw training data never leaves the client — only model updates are shared.")

if not os.path.exists("results/metrics.json"):
    st.warning("No results yet — first run:  python run_experiments.py"); st.stop()
meta = json.load(open("results/metrics.json"))
df = pd.DataFrame(meta["results"])
fed = df[df.model.str.startswith("Federated IID (5")].iloc[0]

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔴 Live Traffic Demo", "🔀 How Data Flows", "🔍 Explanations", "🏆 CICIoT2023 (Real Data)"])

with tab1:
    st.info(f"Data source: {meta['data_source']}  |  Rows: {meta['n_rows']}  |  Attack ratio: {meta['attack_ratio']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Federated F1 Score", fed["f1"])
    c2.metric("Macro-F1", fed["macro_f1"])
    c3.metric("False Positive Rate", fed["fpr"])
    c4.metric("Model Size", f"{fed['model_size_bytes']} bytes", help="Random Forest reference = 2,687,110 bytes")
    st.subheader("Model comparison — same test set for every model")
    st.dataframe(df.drop(columns=["confusion_matrix"], errors="ignore"), width="stretch")
    cols = st.columns(3)
    for col, p in zip(cols, ["results/plots/f1_comparison.png",
                             "results/plots/confusion_matrix_federated.png",
                             "results/plots/feature_importance.png"]):
        if os.path.exists(p): col.image(p)

with tab2:
    st.subheader("Live traffic simulation — data flowing through the trained global model")
    st.write("Each row below is one IoT network-flow record arriving at the IDS. "
             "The federated global model scores it instantly: **Benign** or **Attack**, "
             "with the top reason. This is a simulation on demo data (same pipeline works on CICIoT2023).")
    n_flows = st.slider("How many flows to stream", 10, 60, 30)
    speed = st.slider("Speed (seconds per flow)", 0.1, 1.5, 0.4)
    if st.button("▶ Start Live Traffic", type="primary"):
        import joblib
        from lef_ids.data import generate_synthetic, FEATURES
        from lef_ids.explain import explain_linear
        model = joblib.load("models/global_model.joblib"); scaler = joblib.load("models/scaler.joblib")
        X, y, cats = generate_synthetic(n=500, seed=int(time.time()) % 100000)
        Xs = scaler.transform(X.values)
        counters = st.columns(4)
        ph_total, ph_attack, ph_benign, ph_acc = [c.empty() for c in counters]
        feed = st.empty(); alerts = []
        total = atk = correct = 0
        rows = []
        for i in range(n_flows):
            prob = float(model.predict_proba(Xs[i:i+1])[0, 1]); pred = int(prob >= 0.5)
            total += 1; atk += pred; correct += int(pred == y[i])
            ph_total.metric("Flows processed", total)
            ph_attack.metric("🚨 Attacks detected", atk)
            ph_benign.metric("✅ Benign", total - atk)
            ph_acc.metric("Running accuracy", f"{correct/total:.2f}")
            if pred == 1:
                # Top reason must be a feature pushing TOWARDS attack: the single
                # largest-|contribution| feature can point towards benign (it is
                # outweighed by the rest), which reads wrong on an attack alert.
                exp = explain_linear(model, Xs[i], FEATURES, top_k=5)
                attack_reasons = [f for f in exp["top_features"] if f["direction"] == "towards_attack"]
                reason = attack_reasons[0] if attack_reasons else exp["top_features"][0]
                alerts.append({"#": total, "Actual type": str(cats[i]),
                                 "Attack probability": round(prob, 3),
                                 "Top reason": f"{reason['feature']} ({reason['direction'].replace('_',' ')})"})
            rows.insert(0, {"Flow": total, "Actual": str(cats[i]),
                            "Prediction": "🚨 ATTACK" if pred else "✅ Benign",
                            "Attack prob.": round(prob, 3), "Correct": "✓" if pred == y[i] else "✗"})
            feed.dataframe(pd.DataFrame(rows), width="stretch")
            time.sleep(speed)
        st.success(f"Stream finished: {total} flows, {atk} attacks detected, accuracy {correct/total:.3f}")
        if alerts:
            st.subheader("🚨 Alert details — why each attack was flagged")
            st.dataframe(pd.DataFrame(alerts), width="stretch")

with tab3:
    st.subheader("How data flows through LEF-IDS")
    if os.path.exists("docs/data_flow_diagram.png"): st.image("docs/data_flow_diagram.png")
    st.markdown("""
**Step 1 — Data:** Each IoT site has its own network-flow records (20 features per flow).
**Step 2 — Local training:** Every client trains a small model on *its own* data only.
**Step 3 — Sharing updates, not data:** Clients send only model parameters — **336 bytes per round** — to the server.
**Step 4 — FedAvg:** The server averages the updates (weighted by client data size) into one global model.
**Step 5 — Detection + explanation:** The global model scores new flows and explains each alert with its top features.
**Step 6 — Dashboard:** Analysts see alerts, metrics and explanations here.
""")
    st.success("Key point for the demo: raw traffic NEVER leaves the client. That is the privacy benefit of federated learning.")

with tab4:
    st.subheader("Why was this flagged? — explanations from the experiment run")
    for e in json.load(open("results/sample_explanations.json")):
        st.write(f"**{e['category']}** flow — attack probability **{e['attack_probability']}** — method: {e['method']}")
        st.dataframe(pd.DataFrame(e["top_features"]), width="stretch")

with tab5:
    st.subheader("🏆 Real benchmark results — CICIoT2023")
    if not os.path.exists("real_run/results/metrics.json"):
        st.warning("Real-data run not found on this machine yet. Run:  bash run_ciciot2023.sh")
    else:
        rm = json.load(open("real_run/results/metrics.json"))
        rdf = pd.DataFrame(rm["results"])
        st.info("Dataset: CICIoT2023 balanced subset — 200,000 real flows (100,000 benign + 100,000 attacks, "
                "33 attack types, 39 features) • Source: official CIC release via Hugging Face mirror • Seed 42")
        rfed = rdf[rdf.model.str.startswith("Federated IID (5")].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Federated F1 (real data)", rfed["f1"]); c2.metric("Macro-F1", rfed["macro_f1"])
        c3.metric("False Positive Rate", rfed["fpr"]); c4.metric("Model Size", f"{rfed['model_size_bytes']} bytes")
        st.dataframe(rdf.drop(columns=["confusion_matrix"], errors="ignore"), width="stretch")
        cols = st.columns(3)
        for col, p in zip(cols, ["real_run/results/plots/f1_comparison.png",
                                 "real_run/results/plots/confusion_matrix_federated.png",
                                 "real_run/results/plots/feature_importance.png"]):
            if os.path.exists(p): col.image(p)
        st.caption("Confusion matrix (Federated IID): TN 24,972 • FP 28 • FN 575 • TP 24,425 — "
                   "only 28 false alarms out of 25,000 benign test flows.")
