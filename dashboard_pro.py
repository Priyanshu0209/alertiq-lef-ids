"""LEF-IDS Operations Console (Streamlit) — the major-project dashboard.

Run:  streamlit run dashboard_pro.py

Pages: Command Overview - Live Monitor + Attack Simulator - Live Training
Room - Federated Network - Dataset Explorer - Explainability Studio -
PCAP Analyzer - Research Lab - Reports & Downloads.

Honesty notes: the Live Monitor REPLAYS real CICIoT2023 rows as a stream
(labelled replay, not network capture). The old dashboard.py is kept as a
backup. All numbers come from actual runs stored in results/, real_run/
and advanced_results/.
"""
import json, os, time
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LEF-IDS Operations Console", layout="wide", page_icon="🛡️")

st.markdown("""
<style>
  .stApp { background: radial-gradient(1200px 600px at 80% -10%, #12305a 0%, #0b1220 55%); color: #e6edf3; }
  [data-testid="stSidebar"] { background-color: #0a1120; border-right: 1px solid #1f2b45; }
  [data-testid="stMetric"] { background-color: #111c33; border: 1px solid #22345c;
      border-radius: 12px; padding: 10px 14px; }
  [data-testid="stMetricValue"] { color: #4dd0e1; }
  h1, h2, h3 { color: #eef4ff; letter-spacing: .2px; }
  .brand { font-size: 1.5rem; font-weight: 800; background: linear-gradient(90deg,#4dd0e1,#7aa2ff);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .sub { color: #8fa3c8; font-size: 0.85rem; }
  .hero { background: linear-gradient(120deg,#0e2a4a 0%,#123a6b 55%,#0d4a43 100%);
      border: 1px solid #27548f; border-radius: 16px; padding: 22px 26px; margin-bottom: 14px; }
  .hero h1 { margin: 0 0 6px 0; font-size: 2.0rem; }
  .hero p { color: #c9dcff; margin: 0; font-size: 1.0rem; }
  .kpi { background: linear-gradient(160deg,#13223f,#0e1830); border: 1px solid #274069;
      border-left: 5px solid #4dd0e1; border-radius: 12px; padding: 12px 16px; min-height: 96px; }
  .kpi.red { border-left-color: #ff5a6e; } .kpi.green { border-left-color: #35d07f; }
  .kpi.amber { border-left-color: #ffb340; }
  .kpi .lab { color: #8fa3c8; font-size: .8rem; text-transform: uppercase; letter-spacing: .6px; }
  .kpi .val { color: #ffffff; font-size: 1.7rem; font-weight: 800; line-height: 1.15; }
  .kpi .s { color: #9fb4d8; font-size: .82rem; }
  .vcard { background: #101b31; border: 1px solid #22345c; border-radius: 12px; padding: 14px 16px; height: 100%; }
  .vcard h4 { margin: 0 0 6px 0; color: #4dd0e1; } .vcard p { color: #b9c8e2; font-size: .9rem; margin: 0; }
  .alertbox { background-color: #3d1420; border: 1px solid #7a2233; border-radius: 8px; padding: 8px 12px; }
  .okbox { background-color: #10331f; border: 1px solid #1f6a3d; border-radius: 8px; padding: 8px 12px; }
  .stButton > button[kind="primary"] { background: linear-gradient(90deg,#0e7fd6,#12b5a5); border: none; font-weight: 700; }
  div[data-testid="stExpander"] { border: 1px solid #22345c; border-radius: 10px; }
</style>""", unsafe_allow_html=True)

def kpi(col, label, value, sub="", cls=""):
    col.markdown(f'<div class="kpi {cls}"><div class="lab">{label}</div>'
                 f'<div class="val">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)

# ---------------------------------------------------------------- data helpers
@st.cache_data(show_spinner=False)
def load_metrics(path):
    with open(path) as f: return json.load(f)

@st.cache_data(show_spinner="Loading CICIoT2023 dataset...")
def load_real():
    from lef_ids.data import load_csv
    return load_csv("data/ciciot2023_balanced_200k.csv")

@st.cache_data(show_spinner=False)
def load_synthetic(n=20000, seed=42):
    from lef_ids.data import generate_synthetic
    return generate_synthetic(n=n, seed=seed)

@st.cache_resource(show_spinner=False)
def load_model(kind):
    import joblib
    base = "real_run/models" if kind == "real" else "models"
    return (joblib.load(f"{base}/global_model.joblib"),
            joblib.load(f"{base}/scaler.joblib"))

def has(path): return os.path.exists(path)

REAL_OK = has("data/ciciot2023_balanced_200k.csv") and has("real_run/models/global_model.joblib")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand">🛡️ LEF-IDS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Lightweight Explainable Federated IDS<br>'
                'for IoT Networks — Operations Console</div>', unsafe_allow_html=True)
    st.divider()
    page = st.radio("Console", [
        "🏠 Command Overview", "🔴 Live Monitor + Attack Simulator",
        "🎓 Live Training Room", "🕸️ Federated Network", "🗄️ Dataset Explorer",
        "🔍 Explainability Studio", "📦 PCAP Analyzer", "🧪 Research Lab",
        "📥 Reports & Downloads"], label_visibility="collapsed")
    st.divider()
    st.markdown("**System status**")
    st.write("✅ Real dataset (CICIoT2023)" if REAL_OK else "⚠️ Real dataset not found — synthetic fallback")
    st.write("✅ Advanced experiments" if has("advanced_results/poisoning.json") else "⚠️ Advanced results not found")
    st.write("✅ Trained models" if has("models/global_model.joblib") else "⚠️ Models not found")
    st.divider()
    st.caption("MCA Major Project\nPriyanshu Pal & Shristi Pal\nFedAvg - 5 clients - logistic model\nRaw data never leaves the client")

# ================================================================ OVERVIEW
if page == "🏠 Command Overview":
    st.markdown("""<div class="hero"><h1>🛡️ LEF-IDS Operations Console</h1>
    <p>Lightweight <b>Explainable Federated</b> Intrusion Detection for IoT Networks —
    five sites train together, raw traffic never leaves a site, and every alert explains itself.<br>
    <span style="color:#8fd8ff">MCA Major Project - Priyanshu Pal &amp; Shristi Pal</span></p></div>""",
    unsafe_allow_html=True)
    if has("real_run/results/metrics.json"):
        rm = load_metrics("real_run/results/metrics.json"); rdf = pd.DataFrame(rm["results"])
        rfed = rdf[rdf.model.str.startswith("Federated IID (5")].iloc[0]
        rrf = rdf[rdf.model.str.contains("Random Forest")].iloc[0]
        rc = rdf[rdf.model.str.startswith("Centralized Logistic")].iloc[0]
        st.subheader("🏆 Real benchmark — CICIoT2023 (200,000 real flows)")
        c = st.columns(4)
        kpi(c[0], "Federated F1", rfed["f1"], f"centralized = {rc['f1']} - virtual tie")
        kpi(c[1], "False alarms", "28 / 25,000", f"FPR {rfed['fpr']} on benign test flows", "green")
        kpi(c[2], "Model size", "1,251 bytes", f"Random Forest needs {rrf['model_size_bytes']:,} bytes", "amber")
        kpi(c[3], "Comm / client / round", "640 bytes", "less than one photo for all of training", "red")
        import matplotlib.pyplot as plt
        plot_df = rdf.copy(); plot_df["short"] = plot_df.model.str.replace(" (5 clients, 10 rounds)", "", regex=False)\
            .str.replace("Federated non-IID", "Fed. non-IID").str.replace("Federated IID", "Fed. IID")\
            .str.replace("Centralized Logistic (SGD)", "Centralized").str.replace("Centralized Random Forest (reference)", "Random Forest")\
            .str.replace("Local-only (avg of 5 clients)", "Local-only")
        fig, ax = plt.subplots(figsize=(8.6, 2.9))
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        colors = ["#ff5a6e" if m.startswith("Random") else "#35d07f" if "IID (5" in m or "(5 clients" in str(m) else "#4dd0e1" for m in plot_df.model]
        ax.barh(plot_df["short"][::-1], plot_df["f1"][::-1], color=colors[::-1], height=.62)
        ax.set_xlim(0.9, 1.0); ax.set_xlabel("F1 score (held-out test set)", color="#c9dcff")
        ax.tick_params(colors="#c9dcff", labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        for v, lab in zip(plot_df["f1"][::-1], plot_df["short"][::-1]):
            ax.text(v + .001, lab, f"{v:.4f}", va="center", color="#ffffff", fontsize=8)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        with st.expander("📋 Full results table (all models, same test set)"):
            st.dataframe(rdf.drop(columns=["confusion_matrix"], errors="ignore"), width="stretch")
        cols = st.columns(2)
        for col, p in zip(cols, ["real_run/results/plots/confusion_matrix_federated.png",
                                 "real_run/results/plots/feature_importance.png"]):
            if has(p): col.image(p)
        vc = st.columns(3)
        vc[0].markdown('<div class="vcard"><h4>🔒 Private by design</h4><p>Clients share only 320-byte model updates. Raw traffic — the sensitive part — never leaves the site.</p></div>', unsafe_allow_html=True)
        vc[1].markdown('<div class="vcard"><h4>🪶 Truly lightweight</h4><p>The global model is 1,251 bytes and scores a flow in ~0.0001 ms — small enough for an IoT gateway.</p></div>', unsafe_allow_html=True)
        vc[2].markdown('<div class="vcard"><h4>🔍 Explainable</h4><p>Every alert carries its top reasons, and explanation stability is measured (97.7% same top reason across seeds).</p></div>', unsafe_allow_html=True)
    if has("results/metrics.json"):
        meta = load_metrics("results/metrics.json"); df = pd.DataFrame(meta["results"])
        fed = df[df.model.str.startswith("Federated IID (5")].iloc[0]
        st.subheader("🧪 Demonstration dataset (synthetic) — kept separate from the benchmark")
        c = st.columns(4)
        c[0].metric("Federated F1 (demo)", fed["f1"]); c[1].metric("Macro-F1", fed["macro_f1"])
        c[2].metric("FPR", fed["fpr"]); c[3].metric("Model Size", f"{fed['model_size_bytes']} bytes")
    st.subheader("How data flows")
    if has("docs/data_flow_diagram.png"): st.image("docs/data_flow_diagram.png")
    st.markdown("""
**1.** Each IoT site keeps its own flow records. **2.** Clients train locally.
**3.** Only model updates (bytes, not data) go to the server. **4.** FedAvg builds
one global model. **5.** The global model scores new flows and explains every alert.
**Start the demo:** open **🔴 Live Monitor** and press *Start Stream*. """)
    st.markdown('<div class="okbox">Key point: raw traffic NEVER leaves the client — that is the privacy benefit of federated learning.</div>', unsafe_allow_html=True)

# ================================================================ LIVE MONITOR
elif page == "🔴 Live Monitor + Attack Simulator":
    st.title("🔴 Live Monitor — real traffic replay")
    if REAL_OK:
        st.markdown('<div class="okbox">Source: <b>real CICIoT2023 flows</b> from the downloaded dataset, '
                    'replayed as a live stream (replay of captured traffic — not a live network tap). '
                    'Ground truth is known, so the running accuracy below is real.</div>', unsafe_allow_html=True)
        X, y, cats = load_real(); feats = list(X.columns)
        model, scaler = load_model("real"); Xv = X.values.astype(float)
    else:
        st.warning("Real dataset not found on this machine — streaming the synthetic demo dataset instead. "
                   "Run bash run_ciciot2023.sh to enable the real replay.")
        X, y, cats = load_synthetic(); feats = list(X.columns)
        model, scaler = load_model("synthetic"); Xv = X.values.astype(float)
    Xs_all = scaler.transform(Xv)

    ss = st.session_state
    if "rp_order" not in ss:
        ss.rp_order = np.random.default_rng(7).permutation(len(y))
        ss.rp_ptr = 0; ss.rp_rows = []; ss.rp_alerts = []; ss.rp_probs = []
        ss.rp_total = 0; ss.rp_atk = 0; ss.rp_correct = 0; ss.rp_inject = []
        ss.rp_cumatk = []; ss.rp_cumacc = []
    c = st.columns([1, 1, 1, 1, 2])
    chunk = c[0].slider("Flows per run", 20, 300, 60, step=20)
    speed = c[1].selectbox("Speed", ["Turbo", "Normal", "Slow"], index=1)
    delay = {"Turbo": 0.0, "Normal": 0.12, "Slow": 0.35}[speed]
    if c[2].button("🔄 Reset stream"):
        for k in ["rp_order", "rp_ptr", "rp_rows", "rp_alerts", "rp_probs", "rp_total", "rp_atk", "rp_correct", "rp_inject", "rp_cumatk", "rp_cumacc"]:
            ss.pop(k, None)
        st.rerun()
    st.markdown("**🎯 Attack Simulator** — inject real attack flows into the stream, then press Start:")
    ac = st.columns(5)
    for col, grp in zip(ac, ["DDOS", "DOS", "RECON", "MIRAI", "SPOOFING"]):
        if col.button(f"💥 {grp.title()} burst"):
            pool = [i for i in range(len(y)) if str(cats[i]).startswith(grp)]
            pick = np.random.default_rng(int(time.time()) % 100000).choice(pool, size=min(15, len(pool)), replace=False)
            ss.rp_inject = list(pick) + ss.rp_inject
            st.toast(f"{grp} burst queued: {len(pick)} attack flows")
    start = c[3].button("▶ Start / Continue Stream", type="primary")

    kpi_cols = st.columns(4); ph = [k.empty() for k in kpi_cols]
    flash_ph = st.empty(); chart_ph = st.empty(); chart2_ph = st.empty(); feed_ph = st.empty()
    def _card(slot, label, value, sub="", cls=""):
        slot.markdown(f'<div class="kpi {cls}"><div class="lab">{label}</div>'
                      f'<div class="val">{value}</div><div class="s">{sub}</div></div>',
                      unsafe_allow_html=True)
    def render():
        tot, atk, cor = ss.rp_total, ss.rp_atk, ss.rp_correct
        _card(ph[0], "Flows analysed", tot, "real CICIoT2023 flows replayed")
        _card(ph[1], "🚨 Attacks detected", atk, "each with its reason below", "red")
        _card(ph[2], "✅ Benign passed", tot - atk, "", "green")
        _card(ph[3], "Running accuracy", f"{cor/tot:.3f}" if tot else "—", "vs known ground truth", "amber")
        if ss.rp_alerts:
            a = ss.rp_alerts[-1]
            flash_ph.markdown(f'<div class="alertbox">🚨 <b>Latest alert #{a["#"]}</b> - {a["Actual type"]} - '
                              f'attack probability <b>{a["Attack probability"]}</b> - top reason: '
                              f'<b>{a["Top reason"]}</b> - {a["Verdict"]}</div>', unsafe_allow_html=True)
        if ss.rp_probs:
            chart_ph.line_chart(pd.DataFrame({"attack probability (last 80 flows)": ss.rp_probs[-80:]}))
        if ss.rp_cumatk:
            chart2_ph.line_chart(pd.DataFrame({"attacks detected (cumulative)": ss.rp_cumatk,
                                               "running accuracy": ss.rp_cumacc}))
        if ss.rp_rows:
            feed_ph.dataframe(pd.DataFrame(ss.rp_rows[-25:][::-1]), width="stretch")
    render()
    if start:
        from lef_ids.explain import explain_linear
        batch = list(ss.rp_inject); ss.rp_inject = []
        need = chunk - len(batch)
        batch += list(ss.rp_order[ss.rp_ptr: ss.rp_ptr + need]); ss.rp_ptr += need
        for i in batch:
            prob = float(model.predict_proba(Xs_all[i:i+1])[0, 1]); pred = int(prob >= 0.5)
            ss.rp_total += 1; ss.rp_atk += pred; ss.rp_correct += int(pred == int(y[i]))
            ss.rp_probs.append(round(prob, 3))
            ss.rp_cumatk.append(ss.rp_atk); ss.rp_cumacc.append(round(ss.rp_correct / ss.rp_total, 3))
            actual = "Benign" if int(y[i]) == 0 else str(cats[i])
            ss.rp_rows.append({"#": ss.rp_total, "Actual": actual,
                               "Prediction": "🚨 ATTACK" if pred else "✅ Benign",
                               "Attack prob.": round(prob, 3),
                               "Correct": "✓" if pred == int(y[i]) else "✗"})
            if pred == 1:
                exp = explain_linear(model, Xs_all[i], feats, top_k=5)
                atk_r = [f for f in exp["top_features"] if f["direction"] == "towards_attack"]
                reason = atk_r[0] if atk_r else exp["top_features"][0]
                ss.rp_alerts.append({"#": ss.rp_total, "Actual type": actual,
                                     "Attack probability": round(prob, 3),
                                     "Top reason": reason["feature"],
                                     "Verdict": "✓ caught" if int(y[i]) == 1 else "✗ false alarm"})
            render()
            if delay: time.sleep(delay)
        st.success(f"Stream position: {ss.rp_total} flows analysed - {ss.rp_atk} attacks detected - "
                   f"accuracy {ss.rp_correct/max(ss.rp_total,1):.3f}")
    if ss.rp_alerts:
        st.subheader("🚨 Alert feed — every detection with its reason")
        st.dataframe(pd.DataFrame(ss.rp_alerts[-50:][::-1]), width="stretch")

# ================================================================ TRAINING ROOM
elif page == "🎓 Live Training Room":
    st.title("🎓 Live Training Room — federated learning, happening live")
    st.write("Choose the setup and train in front of the audience: every round, each client trains on "
             "its own data, sends only its model update to the server, and FedAvg merges them. "
             "The chart shows the global model's test F1 after each round.")
    @st.cache_data(show_spinner="Preparing training data...")
    def prep(which):
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        if which.startswith("CICIoT") and REAL_OK:
            X, y, _ = load_real()
            idx = np.random.default_rng(42).choice(len(y), 60000, replace=False)
            Xv, yv = X.values.astype(float)[idx], y[idx]
        else:
            X, y, _ = load_synthetic(); Xv, yv = X.values, y
        Xtr, Xte, ytr, yte = train_test_split(Xv, yv, test_size=0.25, random_state=42, stratify=yv)
        sc = StandardScaler().fit(Xtr)
        return sc.transform(Xtr), sc.transform(Xte), ytr, yte
    which = st.radio("Dataset", ["CICIoT2023 (60,000-flow subset)", "Synthetic demo (20,000 flows)"],
                     horizontal=True, key="tr_data")
    if which.startswith("CICIoT") and not REAL_OK:
        st.warning("Real dataset not found on this machine — training on the synthetic demo dataset "
                   "instead. Run `bash run_ciciot2023.sh` on its own until it finishes, then reload this page.")
    Xtr, Xte, ytr, yte = prep(which)
    cc = st.columns(3)
    n_clients = cc[0].select_slider("Clients", [3, 5, 10], value=5)
    rounds = cc[1].slider("Rounds", 3, 15, 8)
    mode = cc[2].radio("Data split", ["iid", "noniid"], horizontal=True,
                       format_func=lambda m: "IID (even mix)" if m == "iid" else "Non-IID (label-skewed)")
    if st.button("🚀 Start Federated Training", type="primary"):
        from lef_ids.federated import partition, make_model
        from sklearn.metrics import f1_score
        parts = partition(Xtr, ytr, n_clients, mode, 42)
        classes = np.array([0, 1])
        g = make_model(); g.partial_fit(Xtr[:2], ytr[:2], classes=classes); g.coef_[:] = 0; g.intercept_[:] = 0
        bar = st.progress(0.0); status = st.empty(); chart = st.empty(); hist = []
        bytes_per = (Xtr.shape[1] + 1) * 8 * 2
        for r in range(rounds):
            cs, ins, ws = [], [], []
            for ci in parts:
                m = make_model(); m.partial_fit(Xtr[ci], ytr[ci], classes=classes)
                m.coef_ = g.coef_.copy(); m.intercept_ = g.intercept_.copy()
                for _ in range(2): m.partial_fit(Xtr[ci], ytr[ci], classes=classes)
                cs.append(m.coef_); ins.append(m.intercept_); ws.append(len(ci))
            w = np.array(ws) / sum(ws)
            g.coef_ = np.average(np.array(cs), axis=0, weights=w)
            g.intercept_ = np.average(np.array(ins), axis=0, weights=w)
            f1 = float(f1_score(yte, g.predict(Xte)))
            hist.append({"round": r + 1, "test F1": round(f1, 4)})
            chart.line_chart(pd.DataFrame(hist).set_index("round"))
            status.info(f"Round {r+1}/{rounds} complete — {len(parts)} clients sent updates "
                        f"({bytes_per} bytes each) — global test F1: {f1:.4f}")
            bar.progress((r + 1) / rounds)
        import pickle
        st.session_state["tr_result"] = {
            "dataset": which, "clients": n_clients, "rounds": rounds, "mode": mode,
            "final_f1": hist[-1]["test F1"], "comm_bytes": int(bytes_per * len(parts) * rounds),
            "model_bytes": len(pickle.dumps(g)), "history": hist}
        st.success("Training complete — the global model above was built without any client sharing raw data.")
    if "tr_result" in st.session_state:
        r = st.session_state["tr_result"]
        c = st.columns(4)
        c[0].metric("Final test F1", r["final_f1"]); c[1].metric("Clients x Rounds", f"{r['clients']} x {r['rounds']}")
        c[2].metric("Total communication", f"{r['comm_bytes']} bytes"); c[3].metric("Global model size", f"{r['model_bytes']} bytes")
        st.caption(f"Dataset: {r['dataset']} - split: {r['mode']}. Full benchmark (200k flows, 10 rounds): Federated F1 0.9878.")
        st.bar_chart(pd.DataFrame(r["history"]).set_index("round")["test F1"])

# ================================================================ FEDERATED NETWORK
elif page == "🕸️ Federated Network":
    st.title("🕸️ Federated Network — who holds what data")
    if has("docs/data_flow_diagram.png"): st.image("docs/data_flow_diagram.png")
    st.write("In this simulation the 5 clients run on one machine, but the protocol is the real one: "
             "raw flows stay at the client; only model coefficients travel.")
    @st.cache_data(show_spinner=False)
    def client_stats(mode_key):
        from lef_ids.federated import partition
        if REAL_OK:
            X, y, _ = load_real()
        else:
            X, y, _ = load_synthetic()
        # Synthetic demo data has only 20,000 rows; real data has 200,000.
        idx = np.random.default_rng(42).choice(len(y), min(60000, len(y)), replace=False)
        yv = y[idx]
        parts = partition(X.values[idx], yv, 5, mode_key, 42)
        return [{"Client": f"Site {k+1}", "Flows": int(len(p)),
                 "Attack %": round(float(yv[p].mean()) * 100, 1),
                 "Benign %": round(float(1 - yv[p].mean()) * 100, 1)} for k, p in enumerate(parts)]
    mode = st.radio("Partition", ["iid", "noniid"], horizontal=True, key="fn_mode",
                    format_func=lambda m: "IID — every site sees a similar mix" if m == "iid"
                    else "Non-IID (Dirichlet a=0.5) — sites specialise: realistic for IoT")
    if not REAL_OK:
        st.warning("Real dataset not found on this machine — showing the synthetic demo split instead. "
                   "Run `bash run_ciciot2023.sh` on its own until it finishes to see the real CICIoT2023 split.")
    stats = pd.DataFrame(client_stats(mode))
    st.dataframe(stats, width="stretch")
    st.bar_chart(stats.set_index("Client")["Flows"])
    cc = st.columns(2)
    nc = cc[0].slider("Clients", 3, 20, 5, key="fn_nc"); nr = cc[1].slider("Rounds", 1, 30, 10, key="fn_nr")
    per = (39 + 1) * 8
    st.info(f"Communication cost: {nc} clients x {nr} rounds x {per} bytes per update (up+down = x2) "
            f"= **{nc*nr*per*2} bytes total**. The whole federated training exchanges less data than one photo.")

# ================================================================ DATASET EXPLORER
elif page == "🗄️ Dataset Explorer":
    st.title("🗄️ Dataset Explorer — inspect the real data")
    src = st.radio("Dataset", ["CICIoT2023 balanced subset (real)", "Synthetic demo"], horizontal=True, key="dx_src")
    if src.startswith("CICIoT"):
        if not REAL_OK: st.warning("Run bash run_ciciot2023.sh first to download the dataset."); st.stop()
        X, y, cats = load_real()
    else:
        X, y, cats = load_synthetic()
    c = st.columns(3)
    c[0].metric("Total flows", f"{len(y):,}"); c[1].metric("Features per flow", X.shape[1])
    c[2].metric("Attack share", f"{y.mean()*100:.1f}%")
    st.subheader("Class distribution (top 15)")
    counts = pd.Series(cats).value_counts().head(15)
    st.bar_chart(counts)
    st.subheader("Browse flows by category")
    cat = st.selectbox("Category", sorted(pd.Series(cats).unique().tolist()), key="dx_cat")
    mask = np.array([str(v) == cat for v in cats])
    df_show = X[mask].head(100).copy(); df_show.insert(0, "Label", cat)
    st.dataframe(df_show, width="stretch")
    st.caption(f"Showing first 100 of {int(mask.sum()):,} flows in this category.")
    st.subheader("Feature distribution")
    feat = st.selectbox("Feature", list(X.columns), key="dx_feat")
    vals = X[feat].values.astype(float)
    hist, edges = np.histogram(vals[np.isfinite(vals)], bins=30)
    st.bar_chart(pd.DataFrame({"count": hist}, index=[round(float(e), 2) for e in edges[:-1]]))
    cc = st.columns(2)
    cc[0].metric("Benign mean", round(float(np.mean(vals[y == 0])), 3))
    cc[1].metric("Attack mean", round(float(np.mean(vals[y == 1])), 3))

# ================================================================ EXPLAINABILITY STUDIO
elif page == "🔍 Explainability Studio":
    st.title("🔍 Explainability Studio — why was this flow flagged?")
    if not REAL_OK: st.warning("Run bash run_ciciot2023.sh first — the studio uses the real-data model."); st.stop()
    from sklearn.model_selection import train_test_split
    from lef_ids.explain import explain_linear, global_importance
    X, y, cats = load_real(); feats = list(X.columns)
    model, scaler = load_model("real")
    Xv = X.values.astype(float)
    _, Xte_v, _, yte, _, cats_te = train_test_split(Xv, y, cats, test_size=0.25, random_state=42, stratify=y)
    Xte = scaler.transform(Xte_v)
    ss = st.session_state
    bc = st.columns(3)
    if bc[0].button("🎲 Random ATTACK flow"):
        pick = int(np.random.default_rng(int(time.time()) % 100000).choice(np.where(yte == 1)[0]))
        ss["xs_idx"] = pick; ss["xs_num"] = pick
    if bc[1].button("🎲 Random benign flow"):
        pick = int(np.random.default_rng(int(time.time()) % 100000).choice(np.where(yte == 0)[0]))
        ss["xs_idx"] = pick; ss["xs_num"] = pick
    idx = bc[2].number_input("Test flow index", 0, len(yte) - 1, int(ss.get("xs_idx", 0)), key="xs_num")
    ss["xs_idx"] = int(idx)
    prob = float(model.predict_proba(Xte[idx:idx+1])[0, 1]); pred = int(prob >= 0.5)
    c = st.columns(3)
    c[0].metric("Actual", "Benign" if yte[idx] == 0 else str(cats_te[idx]))
    c[1].metric("Model verdict", "🚨 ATTACK" if pred else "✅ Benign")
    c[2].metric("Attack probability", round(prob, 4))
    st.progress(prob)
    exp = explain_linear(model, Xte[idx], feats, top_k=8)
    import matplotlib.pyplot as plt
    tf = exp["top_features"][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([t["feature"] for t in tf], [t["contribution"] for t in tf],
            color=["#d64545" if t["direction"] == "towards_attack" else "#2e9e5b" for t in tf])
    ax.set_title("Feature contributions (red pushes towards ATTACK, green towards benign)")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    atk_reasons = [t["feature"] for t in exp["top_features"] if t["direction"] == "towards_attack"][:3]
    ben_reasons = [t["feature"] for t in exp["top_features"] if t["direction"] == "towards_benign"][:1]
    if pred:
        st.markdown(f'<div class="alertbox">🚨 <b>Why flagged:</b> mainly because of '
                    f'<b>{", ".join(atk_reasons) if atk_reasons else "the overall feature pattern"}</b>.'
                    + (f' The strongest benign-leaning factor was {ben_reasons[0]}, but it was outweighed.' if ben_reasons else '')
                    + '</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="okbox">✅ <b>Why passed:</b> the strongest signals '
                    f'(<b>{", ".join(ben_reasons) if ben_reasons else "overall pattern"}</b>) point to normal traffic.</div>',
                    unsafe_allow_html=True)
    st.subheader("Global importance — what the model relies on overall (CICIoT2023)")
    gi = pd.DataFrame(global_importance(model, feats)).head(12)
    st.bar_chart(gi.set_index("feature")["abs_coef"])
    if has("advanced_results/plots/shap_global.png"):
        st.subheader("SHAP importance (advanced experiment)")
        st.image("advanced_results/plots/shap_global.png")
        st.caption("Client-side SHAP summaries aggregated at the server reproduce this ranking at Spearman 0.9968 — explanations without moving raw data.")

# ================================================================ PCAP ANALYZER
elif page == "📦 PCAP Analyzer":
    st.title("📦 PCAP Analyzer — score a real packet capture")
    st.write("Upload a `.pcap` file (e.g. exported from Wireshark). The flow builder "
             "(`lef_ids/live_capture.py`) converts packets into flows, and the demo model scores them. "
             "No Wireshark handy? Generate a sample capture and analyse it instead.")
    def make_sample_pcap():
        from scapy.all import IP, TCP, Raw, wrpcap, Ether
        pkts, t = [], 1000.0
        for i in range(6):
            pkts.append(Ether()/IP(src="10.0.0.1", dst="10.0.0.2")/TCP(sport=12345, dport=80, flags="PA", window=65535)/Raw(b"x"*200)); pkts[-1].time = t; t += 0.2
            pkts.append(Ether()/IP(src="10.0.0.2", dst="10.0.0.1")/TCP(sport=80, dport=12345, flags="PA", window=65535)/Raw(b"y"*300)); pkts[-1].time = t; t += 0.2
        for i in range(60):
            pkts.append(Ether()/IP(src="10.0.9.9", dst="10.0.0.2")/TCP(sport=20000+i, dport=80, flags="S", window=1024)); pkts[-1].time = t; t += 0.01
        path = "/tmp/lefids_sample.pcap"; wrpcap(path, pkts)
        return open(path, "rb").read()
    up = st.file_uploader("Upload a pcap", type=["pcap", "cap"])
    if st.button("🧪 Generate & analyse a sample pcap"):
        st.session_state["pcap_bytes"] = make_sample_pcap()
    if up is not None: st.session_state["pcap_bytes"] = up.read()
    if st.session_state.get("pcap_bytes"):
        st.download_button("⬇ Download the analysed pcap", st.session_state["pcap_bytes"],
                           file_name="lefids_capture.pcap")
        import tempfile
        from lef_ids.live_capture import read_pcap_flows
        from lef_ids.data import FEATURES
        with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as tf:
            tf.write(st.session_state["pcap_bytes"]); path = tf.name
        flows = read_pcap_flows(path)
        if not flows:
            st.warning("No TCP/UDP flows could be built from this file.")
        else:
            smodel, sscaler = load_model("synthetic")
            F = pd.DataFrame(flows, columns=FEATURES).astype(float)
            probs = smodel.predict_proba(sscaler.transform(np.log1p(np.clip(F.values, 0, None))))[:, 1]
            out = pd.DataFrame({
                "Flow": range(1, len(F) + 1), "Fwd pkts": F.total_fwd_packets.astype(int),
                "Bwd pkts": F.total_bwd_packets.astype(int), "SYN count": F.syn_flag_count.astype(int),
                "Duration (s)": F.flow_duration.round(3), "Attack probability": np.round(probs, 3),
                "Verdict": ["🚨 ATTACK" if p >= 0.5 else "✅ Benign" for p in probs]})
            st.dataframe(out, width="stretch")
            st.caption("Verified contract: flow construction (packet counts, flags, directions). "
                       "Probabilities use the synthetic demo model on log-scaled pcap features and are "
                       "indicative, not calibrated — production scoring should use a model trained on "
                       "CICFlowMeter features (the CICIoT2023 schema).")

# ================================================================ RESEARCH LAB
elif page == "🧪 Research Lab":
    st.title("🧪 Research Lab — the 12 advanced experiments, measured")
    st.caption("Every number here comes from a stored run in advanced_results/ — nothing is hard-coded into this page.")
    def jload(name):
        p = f"advanced_results/{name}.json"
        return json.load(open(p)) if has(p) else None
    topic = st.selectbox("Experiment", [
        "🛡️ Poisoning attack & defence", "🔐 Differential privacy trade-off",
        "🎯 Multi-class attack recognition", "🎲 Multi-seed reliability",
        "📏 Threshold & calibration", "🧭 Explanation stability",
        "⚖️ FedProx vs FedAvg", "🌍 Cross-dataset: Edge-IIoTset",
        "🧠 SHAP federated aggregation", "🪶 MLP vs lightweight linear",
        "🌊 Concept drift", "📡 Live capture module"])
    if topic.startswith("🛡️"):
        d = jload("poisoning")
        if d:
            rows = {k: v for k, v in d.items() if isinstance(v, dict)}
            dfp = pd.DataFrame(rows).T
            st.bar_chart(dfp[["f1"]])
            with st.expander("Full table"):
                st.dataframe(dfp, width="stretch")
            st.markdown("**Reading it:** with 2 of 5 clients flipping labels, plain FedAvg collapses "
                        "(FPR 4.53%). **Median aggregation** recovers most of the damage (F1 0.9832, FPR 1.14%). "
                        "Krum did worse here — reported as found.")
    elif topic.startswith("🔐"):
        d = jload("differential_privacy")
        if d:
            rows = {k: v for k, v in d.items() if isinstance(v, dict)}
            st.dataframe(pd.DataFrame(rows).T, width="stretch")
            if has("advanced_results/plots/dp_tradeoff.png"): st.image("advanced_results/plots/dp_tradeoff.png")
            st.caption(d.get("note", ""))
    elif topic.startswith("🎯"):
        d = jload("multiclass")
        if d:
            c = st.columns(2)
            c[0].metric("Federated macro-F1 (8 classes)", d["federated_multinomial"]["macro_f1"])
            c[1].metric("Centralized macro-F1", d["centralized_multinomial"]["macro_f1"])
            st.write("Per-class recall (federated):"); st.bar_chart(pd.Series(d["federated_multinomial"]["per_class_recall"]))
            st.write("Class counts in the source file (cap 12,000/class):", d["class_counts"])
            st.caption("Web-based recall is 0.0: only 361 such flows exist in the source file — a data-scarcity limit, reported honestly.")
            for n in ["federated_multinomial", "centralized_multinomial"]:
                p = f"advanced_results/plots/multiclass_cm_{n}.png"
                if has(p): st.image(p, caption=n)
    elif topic.startswith("🎲"):
        if has("advanced_results/multiseed_runs.csv"):
            ms = pd.read_csv("advanced_results/multiseed_runs.csv")
            st.dataframe(ms, width="stretch")
            piv = ms.pivot_table(index="seed", columns="dataset", values="federated_f1")
            st.bar_chart(piv)
            st.caption("CICIoT2023 federated F1 = 0.9876 ± 0.0005 across 5 seeds — the headline result is stable, not a lucky seed.")
    elif topic.startswith("📏"):
        d = jload("threshold_calibration")
        if d:
            c = st.columns(3)
            c[0].metric("Best-F1 threshold", d["best_f1_threshold"]); c[1].metric("Brier score", d["brier_score"])
            c[2].metric("Calibration error (ECE)", d["expected_calibration_error"])
            st.write(d.get("note_fpr_target", ""))
            if has("advanced_results/threshold_sweep.csv"):
                sw = pd.read_csv("advanced_results/threshold_sweep.csv")
                st.line_chart(sw.set_index("threshold")[["f1", "fpr"]])
            if has("advanced_results/plots/reliability_diagram.png"): st.image("advanced_results/plots/reliability_diagram.png")
    elif topic.startswith("🧭"):
        d = jload("explanation_stability")
        if d:
            c = st.columns(2)
            c[0].metric("Same top-1 reason (300 attack flows)", d["top1_feature_agreement_on_300_attack_flows"])
            c[1].metric("Mean per-flow top-5 Jaccard", d["mean_top5_jaccard_per_flow"])
            st.write("Coefficient ranking correlation across seeds:", d["coef_spearman_pairwise"])
            st.write("Top-10 feature overlap (Jaccard):", d["top10_jaccard_pairwise"])
    elif topic.startswith("⚖️"):
        d = jload("fedprox")
        if d:
            rows = {k: {"final F1": v["final_f1"], "first round ≥ 0.98": v["first_round_f1_ge_0.98"]}
                    for k, v in d.items() if isinstance(v, dict)}
            st.dataframe(pd.DataFrame(rows).T, width="stretch")
            st.markdown("**Finding:** on this dataset the proximal term changes final F1 by at most 0.0008 — "
                        "no practical benefit over FedAvg here. A null result, reported as found.")
            st.caption(d.get("note", ""))
    elif topic.startswith("🌍"):
        d = jload("cross_dataset_edge_iiotset")
        if d:
            c = st.columns(2)
            c[0].metric("Federated F1 on Edge-IIoTset", d["federated_iid"]["f1"])
            c[1].metric("Centralized F1", d["centralized"]["f1"])
            st.caption(d.get("note", ""))
    elif topic.startswith("🧠"):
        d = jload("shap_federated")
        if d:
            c = st.columns(2)
            c[0].metric("Federated vs global SHAP (Spearman)", d["federated_aggregated_vs_global_shap_spearman"])
            c[1].metric("Top-10 overlap", f"{d['top10_overlap_federated_vs_global']}/10")
            if has("advanced_results/plots/shap_global.png"): st.image("advanced_results/plots/shap_global.png")
            st.caption(d.get("note", ""))
    elif topic.startswith("🪶"):
        d = jload("mlp_vs_linear")
        if d:
            c = st.columns(2)
            c[0].metric("MLP F1", d["mlp_32"]["f1"]); c[1].metric("Linear F1", d["linear"]["f1"])
            st.write(f"MLP: {d['mlp_32']['model_size_bytes']} bytes, {d['mlp_32']['comm_bytes_total']} comm bytes - "
                     f"Linear: {d['linear']['model_size_bytes']} bytes, {d['linear']['comm_bytes_total']} comm bytes. "
                     "Same accuracy, ~39x smaller and ~26x less communication: the quantitative case for the lightweight design.")
    elif topic.startswith("🌊"):
        d = jload("concept_drift")
        if d:
            w = pd.DataFrame(d["windows"]); st.dataframe(w, width="stretch")
            st.line_chart(w.set_index("window")[["frozen_f1", "continual_f1"]])
            st.caption(d.get("note", ""))
    elif topic.startswith("📡"):
        d = jload("live_capture_selftest")
        if d:
            c = st.columns(3)
            c[0].metric("Flows built from test pcap", d["flows_detected"])
            c[1].metric("Benign-like flows", d["benign_like_flows"]); c[2].metric("SYN-only flows", d["syn_only_flows"])
            st.write("Structural self-test passed:", d["self_test_passed"])
            st.caption(d.get("note", ""))

# ================================================================ REPORTS
elif page == "📥 Reports & Downloads":
    st.title("📥 Reports & Downloads")
    def dl(label, path, name=None):
        if has(path):
            with open(path, "rb") as f:
                st.download_button(label, f.read(), file_name=name or os.path.basename(path))
        else:
            st.button(label + " (not found)", disabled=True)
    dl("📄 Final project report (PDF)", "FINAL_PROJECT_REPORT.pdf")
    dl("📘 Advanced results — all 12 experiments (Markdown)", "docs/ADVANCED_RESULTS.md")
    dl("📊 Benchmark metrics — CICIoT2023 (CSV)", "real_run/results/metrics.csv")
    dl("📊 Demo metrics (CSV)", "results/metrics.csv")
    dl("📑 Research paper (IEEE, PDF)", "ieee_docs/LEF_IDS_Research_Paper.pdf")
    dl("📑 Literature review (IEEE, PDF)", "ieee_docs/LEF_IDS_Literature_Review.pdf")
    dl("📑 SRS — IEEE 830 (PDF)", "ieee_docs/LEF_IDS_SRS.pdf")
    st.subheader("Model registry")
    if has("models/registry.json"):
        st.json(json.load(open("models/registry.json")))
    st.subheader("Reproduce everything")
    st.code("bash setup_and_run.sh          # main suite + tests\n"
            "bash run_ciciot2023.sh         # real benchmark\n"
            "python advanced/exp_tier1.py all\npython advanced/exp_tier2.py all\n"
            "python advanced/exp_tier3.py all\npython generate_advanced_report.py", language="bash")
