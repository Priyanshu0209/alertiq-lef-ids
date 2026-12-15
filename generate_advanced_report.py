"""Compile advanced_results/*.json into docs/ADVANCED_RESULTS.md + model registry."""
import json, os, glob, datetime
ROOT = os.path.dirname(os.path.abspath(__file__))
res = {}
for f in glob.glob(os.path.join(ROOT, "advanced_results", "*.json")):
    with open(f) as fh: res[os.path.basename(f)[:-5]] = json.load(fh)

def sec(title, key, render):
    if key not in res: return f"## {title}\n\n_Not run / failed — see advanced_results/{key} files._\n"
    return f"## {title}\n\n{render(res[key])}\n"

out = ["# LEF-IDS — Advanced Extensions: Results\n",
       "All experiments below were actually executed on this codebase. Datasets, "
       "subsets and limitations are stated per experiment; synthetic-data items are "
       "labelled as simulations.\n"]
out.append(sec("1. Multi-Class Attack Classification (CICIoT2023)", "multiclass", lambda d:
    f"Classes: {', '.join(d['classes'])}. Counts: {d['class_counts']}.\n\n"
    f"- Centralized multinomial: accuracy **{d['centralized_multinomial']['accuracy']}**, macro-F1 **{d['centralized_multinomial']['macro_f1']}**\n"
    f"- Federated multinomial (FedAvg): accuracy **{d['federated_multinomial']['accuracy']}**, macro-F1 **{d['federated_multinomial']['macro_f1']}**\n"
    f"- Federated per-class recall: {d['federated_multinomial']['per_class_recall']}\n"))
out.append(sec("2. Multi-Seed Reliability (5 seeds)", "multiseed", lambda d:
    "\n".join(f"- {k}: centralized F1 {v['centralized_f1']['mean']} ± {v['centralized_f1']['std']}, "
              f"federated F1 {v['federated_f1']['mean']} ± {v['federated_f1']['std']}"
              for k, v in d["summary_mean_std"].items()) + "\n"))
out.append(sec("3. Threshold Tuning & Calibration (CICIoT2023, federated)", "threshold_calibration", lambda d:
    f"- Best-F1 threshold **{d['best_f1_threshold']}** (F1 {d['best_f1']}, FPR {d['fpr_at_best']}, recall {d['recall_at_best']}) vs default 0.5\n"
    f"- Threshold for FPR ≤ 0.1%: {d['threshold_for_fpr_le_0.001']} (recall {d['recall_at_fpr_le_0.001']})\n"
    f"- Brier score {d['brier_score']}, expected calibration error {d['expected_calibration_error']}\n"))
out.append(sec("4. Explanation Stability", "explanation_stability", lambda d:
    f"- Global coefficient Spearman (seed pairs): {d['coef_spearman_pairwise']}\n"
    f"- Top-10 feature Jaccard: {d['top10_jaccard_pairwise']}\n"
    f"- Same top-1 reason on 300 attack flows: **{d['top1_feature_agreement_on_300_attack_flows']}** of flows; mean per-flow top-5 Jaccard {d['mean_top5_jaccard_per_flow']}\n"))
out.append(sec("5. Poisoning Attack & Robust Aggregation", "poisoning", lambda d:
    "\n".join(f"- {k}: F1 {v['f1']}, FPR {v['fpr']}, recall {v['recall']}" for k, v in d.items() if isinstance(v, dict)) + f"\n\n{d['note']}\n"))
out.append(sec("6. Differential Privacy (update noise)", "differential_privacy", lambda d:
    "\n".join(f"- {k}: F1 {v['f1']}, FPR {v['fpr']}" for k, v in d.items() if isinstance(v, dict)) + f"\n\n{d['note']}\n"))
out.append(sec("7. FedProx vs FedAvg (non-IID)", "fedprox", lambda d:
    "\n".join(f"- mu={k[3:]}: final F1 {v['final_f1']}, first round ≥0.98: {v['first_round_f1_ge_0.98']}" for k, v in d.items() if isinstance(v, dict)) + f"\n\n{d['note']}\n"))
out.append(sec("8. Cross-Dataset Validation — Edge-IIoTset", "cross_dataset_edge_iiotset", lambda d:
    f"- File: {d['file']}, rows used {d['rows_used']}, attack share {d['attack_share']}\n"
    f"- Centralized F1 **{d['centralized']['f1']}**, Federated F1 **{d['federated_iid']['f1']}** (FPR {d['federated_iid']['fpr']})\n\n{d['note']}\n"))
out.append(sec("9. SHAP & Federated Explanation Aggregation", "shap_federated", lambda d:
    f"- SHAP vs |coefficient| ranking Spearman: {d['shap_vs_coef_spearman']}\n"
    f"- Federated-aggregated SHAP vs global SHAP Spearman: **{d['federated_aggregated_vs_global_shap_spearman']}**, top-10 overlap {d['top10_overlap_federated_vs_global']}/10\n"
    f"- Global top-10 (SHAP): {', '.join(d['global_top10_shap'])}\n"))
out.append(sec("10. Federated MLP vs Linear", "mlp_vs_linear", lambda d:
    f"- MLP (32 hidden): F1 **{d['mlp_32']['f1']}**, {d['mlp_32']['n_parameters']} parameters, model {d['mlp_32']['model_size_bytes']} bytes, comm {d['mlp_32']['comm_bytes_total']} bytes\n"
    f"- Linear: F1 **{d['linear']['f1']}**, model {d['linear']['model_size_bytes']} bytes, comm {d['linear']['comm_bytes_total']} bytes\n"))
out.append(sec("11. Live Capture Module — Self-Test", "live_capture_selftest", lambda d:
    f"- Flows detected in test pcap: {d['flows_detected']} (benign-like {d['benign_like_flows']}, SYN-only {d['syn_only_flows']})\n"
    f"- Benign flow attack probability {d['benign_flow_attack_probability']}; SYN-flood flows mean {d['syn_flood_flows_mean_attack_probability']}; self-test passed: **{d['self_test_passed']}**\n"))
if "concept_drift" in res:
    rows = "\n".join(f"| {w['window']} | {w['attack_ratio']} | {w['frozen_f1']} | {w['continual_f1']} |" for w in res["concept_drift"]["windows"])
    out.append(f"## 12. Concept Drift Simulation (synthetic)\n\n| Window | Attack share | Frozen F1 | Retrained F1 |\n|---|---|---|---|\n{rows}\n\n{res['concept_drift']['note']}\n")

with open(os.path.join(ROOT, "docs", "ADVANCED_RESULTS.md"), "w") as f:
    f.write("\n".join(out))
registry = {"generated": datetime.date.today().isoformat(), "models": [
    {"name": "lef-ids-global-synthetic", "file": "models/global_model.joblib", "type": "federated_logistic",
     "trained_on": "synthetic demo (20k)", "metrics_file": "results/metrics.json"},
    {"name": "lef-ids-global-ciciot2023", "file": "real_run/models/global_model.joblib", "type": "federated_logistic",
     "trained_on": "CICIoT2023 balanced 200k subset", "metrics_file": "real_run/results/metrics.json"}]}
with open(os.path.join(ROOT, "models", "registry.json"), "w") as f:
    json.dump(registry, f, indent=2)
print("ADVANCED_RESULTS.md + registry.json written;", len(res), "result files found")
