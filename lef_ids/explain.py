"""Explainability: linear contribution explanations (+ optional SHAP).

For the SGD logistic global model, contribution_i = x_scaled_i * coef_i is an
exact decomposition of the log-odds (before the intercept) -- labelled as a
'linear contribution' explanation, not SHAP. If `shap` is installed and a
tree model is passed, explain_shap() uses shap.TreeExplainer instead.
"""
import numpy as np

def explain_linear(model, x_scaled, feature_names, top_k=5):
    coef = model.coef_[0]
    contrib = x_scaled * coef
    order = np.argsort(-np.abs(contrib))
    out = []
    for i in order[:top_k]:
        out.append({"feature": feature_names[i], "value": round(float(x_scaled[i]),3),
                    "contribution": round(float(contrib[i]),3),
                    "direction": "towards_attack" if contrib[i] > 0 else "towards_benign"})
    return {"method": "linear_contribution (exact for logistic model)",
            "intercept": round(float(model.intercept_[0]),3), "top_features": out}

def global_importance(model, feature_names):
    coef = np.abs(model.coef_[0]); order = np.argsort(-coef)
    return [{"feature": feature_names[i], "abs_coef": round(float(coef[i]),3)} for i in order]

def explain_shap(model, X_background, x_row, feature_names, top_k=5):
    import shap  # optional dependency
    expl = shap.TreeExplainer(model)
    vals = expl.shap_values(x_row.reshape(1,-1))
    v = np.array(vals).reshape(-1) if not isinstance(vals, list) else np.array(vals[-1]).reshape(-1)
    order = np.argsort(-np.abs(v))
    return {"method": "SHAP (TreeExplainer)",
            "top_features": [{"feature": feature_names[i], "contribution": round(float(v[i]),3),
                              "direction": "towards_attack" if v[i] > 0 else "towards_benign"}
                             for i in order[:top_k]]}
