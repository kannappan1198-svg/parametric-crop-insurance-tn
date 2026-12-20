"""
STAGE 4 -- SHAP Attribution
================================================================================
Consumes the Stage 1/2 models from final_extended_model.py (two-stage XGBoost:
loss-event classifier ensemble + severity regressor) and produces:

  1. Global attribution  -- which features drive loss-event risk vs. severity,
     ranked by mean |SHAP|, computed separately for each model since they
     answer different questions ("will there be a loss event?" vs.
     "how severe is it, given a loss event?").
  2. Per-claim attribution -- for any single district/crop/year row, the
     top-K features pushing the prediction up or down, in a JSON shape
     designed to be handed straight to Stage 5 (the LLM explainer) as
     grounding context, so the LLM narrates real SHAP numbers instead of
     hallucinating reasons.
  3. Saved artifacts: global importances (CSV + JSON), SHAP summary plots
     (PNG) for both models, and a sample of per-claim explanations (JSON).

Design notes
------------
- The Stage 1 "classifier" is actually an ensemble of K XGBClassifiers
  (train_stratified_ensemble in final_extended_model.py), one per
  negative-class chunk, because of the ~9.3% positive rate. SHAP values from
  a single tree model aren't directly comparable across an ensemble trained
  on different row subsets, so we run shap.TreeExplainer on EACH ensemble
  member against the same evaluation matrix and average the raw SHAP arrays
  -- mirroring how ensemble_predict_proba() averages probabilities. This
  keeps attribution consistent with what the ensemble actually predicts.
- The Stage 2 regressor is a single XGBRegressor trained only on loss-event
  rows, so its SHAP values are computed directly with one TreeExplainer.
- SHAP's TreeExplainer natively supports XGBoost's categorical splits
  (district, crop) via the same enable_categorical models -- no one-hot
  encoding needed, and importances for district/crop come out as single
  features rather than fragmented per-category columns.
"""
import json
import sys
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/claude")
from final_extended_model import (
    load_data, correlation_prune, train_stratified_ensemble,
    optimize_threshold, TARGET_REG, TARGET_CLF,
    apply_payout_tiers, compute_payout_soft_gate, PAYOUT_TIERS,
)

OUT_DIR = "/home/claude"


# --------------------------------------------------------------------------
# 1. Train (or reuse) the Stage 1 + Stage 2 models
# --------------------------------------------------------------------------
def train_final_models(df, feature_cols, clf_params, reg_params, seed=42):
    rng = np.random.default_rng(seed)
    classifiers, k = train_stratified_ensemble(df[feature_cols], df[TARGET_CLF], clf_params, rng)
    regressor = xgb.XGBRegressor(**reg_params)
    loss_mask = df[TARGET_CLF] == 1
    regressor.fit(df[feature_cols][loss_mask], df.loc[loss_mask, TARGET_REG])
    return classifiers, regressor, k


# --------------------------------------------------------------------------
# 2. SHAP for the classifier ENSEMBLE (average across members)
# --------------------------------------------------------------------------
def ensemble_shap_values(classifiers, X):
    """Average SHAP values (and expected_value) across ensemble members,
    evaluated on the SAME X for every member -- consistent with how
    ensemble_predict_proba averages predict_proba across members."""
    all_shap = []
    all_base = []
    for clf in classifiers:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X)
        # binary XGBClassifier -> shap_values is already the "positive class" contributions
        all_shap.append(sv)
        all_base.append(explainer.expected_value)
    return np.mean(all_shap, axis=0), float(np.mean(all_base))


# --------------------------------------------------------------------------
# 3. Global attribution tables
# --------------------------------------------------------------------------
def global_importance(shap_values, feature_cols, label):
    mean_abs = np.abs(shap_values).mean(axis=0)
    imp = pd.Series(mean_abs, index=feature_cols).sort_values(ascending=False)
    print(f"\n=== Global attribution -- {label} (mean |SHAP|) ===")
    print(imp.to_string(float_format=lambda x: f"{x:.4f}"))
    return imp


def save_summary_plot(shap_values, X, filename, title):
    plt.figure()
    shap.summary_plot(shap_values, X, show=False, plot_size=(9, 6))
    plt.title(title)
    plt.tight_layout()
    path = f"{OUT_DIR}/{filename}"
    plt.savefig(path, dpi=140)
    plt.close()
    return path


# --------------------------------------------------------------------------
# 4. Per-claim attribution payload (for Stage 5 LLM explainer)
# --------------------------------------------------------------------------
def explain_claim(row_idx, df, feature_cols,
                   clf_shap, clf_base, clf_proba, clf_threshold,
                   reg_shap, reg_base, reg_pred, top_k=5,
                   full_severity_pred=None, margin=0.10, tiers=PAYOUT_TIERS):
    """
    full_severity_pred: OPTIONAL full-length array (aligned to df's row
    order) of the regressor's severity prediction for EVERY row, not just
    loss-event rows. Required to compute a real soft-gated payout_pct here
    -- without it, this falls back to the old hard-gate boolean only, which
    is exactly the bug that produced a silent 0% payout for a P=0.90 row
    (Erode/Chickpea/2012): the hard gate flag was reported as the decision,
    when the actual fix (compute_payout_soft_gate, in final_extended_model.py)
    was never being called here at all.
    """
    row = df.iloc[row_idx]
    feat_vals = row[feature_cols].to_dict()
    proba = float(clf_proba[row_idx])

    clf_contribs = sorted(
        zip(feature_cols, clf_shap[row_idx]),
        key=lambda t: abs(t[1]), reverse=True,
    )[:top_k]

    payload = {
        "district": row["district"],
        "crop": row["crop"],
        "year": int(row["year"]) if "year" in row else None,
        "loss_event_probability": round(proba, 4),
        "predicted_loss_event": bool(proba >= clf_threshold),  # informational only -- NOT the payout decision
        "actual_loss_event": int(row[TARGET_CLF]),
        "classifier_base_rate": round(clf_base, 4),
        "top_risk_drivers": [
            {"feature": f, "value": feat_vals[f], "shap_contribution": round(float(v), 4),
             "direction": "increases risk" if v > 0 else "decreases risk"}
            for f, v in clf_contribs
        ],
    }

    severity_pred_value = None
    if reg_shap is not None and row_idx in reg_shap["index_map"]:
        i = reg_shap["index_map"][row_idx]
        severity_pred_value = float(reg_pred[i])
        sev_contribs = sorted(
            zip(feature_cols, reg_shap["values"][i]),
            key=lambda t: abs(t[1]), reverse=True,
        )[:top_k]
        payload["predicted_severity_pct"] = round(severity_pred_value, 2)
        payload["actual_severity_pct"] = round(float(row[TARGET_REG]), 2)
        payload["severity_base_value"] = round(reg_shap["base"], 2)
        payload["top_severity_drivers"] = [
            {"feature": f, "value": feat_vals[f], "shap_contribution": round(float(v), 4),
             "direction": "increases severity" if v > 0 else "decreases severity"}
            for f, v in sev_contribs
        ]
    elif full_severity_pred is not None:
        # Row wasn't an actual loss event (so no SHAP was computed for it in
        # the regressor's training-only pass), but we can still get a point
        # prediction for payout purposes.
        severity_pred_value = float(full_severity_pred[row_idx])
        payload["predicted_severity_pct"] = round(severity_pred_value, 2)

    # THE ACTUAL FIX: compute the real payout using the soft gate, not the
    # hard-gate boolean above. This is what should drive any real payout
    # decision and what Stage 5 should narrate -- "predicted_loss_event"
    # above is kept only as diagnostic context.
    if severity_pred_value is not None:
        payout_fraction = float(compute_payout_soft_gate(
            np.array([proba]), np.array([severity_pred_value]), clf_threshold, margin=margin, tiers=tiers
        )[0])
        payload["payout_pct"] = round(payout_fraction * 100, 1)
        payload["payout_mode"] = "soft_gate"
        payload["payout_gate_margin"] = margin
    else:
        payload["predicted_severity_pct"] = None
        payload["note"] = "No severity estimate available for this row -- pass full_severity_pred to get one."
        payload["payout_pct"] = None
        payload["payout_mode"] = None

    return payload


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
if __name__ == "__main__":
    df, feature_cols = load_data()
    pruned_feats = correlation_prune(df, feature_cols)
    print(f"\nUsing {len(pruned_feats)} pruned features: {pruned_feats}")

    n_pos, n_neg = int(df[TARGET_CLF].sum()), int(len(df) - df[TARGET_CLF].sum())
    spw = n_neg / n_pos

    # Reasonable fixed hyperparams (kept close to the ranges final_extended_model.py
    # tunes with Optuna) -- attribution is about explaining the model's learned
    # behavior, not re-running a fresh 25-trial search each time.
    clf_params = {
        "n_estimators": 250, "max_depth": 3, "learning_rate": 0.05,
        "subsample": 0.85, "colsample_bytree": 0.8, "min_child_weight": 3,
        "objective": "binary:logistic", "tree_method": "hist",
        "enable_categorical": True, "random_state": 42,
        "eval_metric": "logloss", "scale_pos_weight": spw,
    }
    reg_params = {
        "n_estimators": 180, "max_depth": 3, "learning_rate": 0.05,
        "subsample": 0.85, "colsample_bytree": 0.8, "min_child_weight": 3,
        "objective": "reg:squarederror", "tree_method": "hist",
        "enable_categorical": True, "random_state": 42,
    }

    classifiers, regressor, k = train_final_models(df, pruned_feats, clf_params, reg_params)
    print(f"\nTrained {k}-member classifier ensemble + 1 severity regressor.")

    # ---- Classifier attribution (whole dataset) ----
    X_all = df[pruned_feats]
    clf_shap, clf_base = ensemble_shap_values(classifiers, X_all)

    from final_extended_model import ensemble_predict_proba
    clf_proba = ensemble_predict_proba(classifiers, X_all)
    clf_threshold, clf_f1 = optimize_threshold(df[TARGET_CLF].values, clf_proba)
    print(f"\n(Using in-sample-optimal threshold {clf_threshold:.2f}, F1={clf_f1:.3f}, "
          f"for illustration only -- production threshold should come from the "
          f"held-out grouped-CV result in final_extended_model.py)")

    clf_importance = global_importance(clf_shap, pruned_feats, "Stage 1 classifier (loss-event risk)")
    clf_plot_path = save_summary_plot(clf_shap, X_all, "shap_summary_classifier.png",
                                       "SHAP summary -- loss-event risk drivers")

    # ---- Regressor attribution (loss-event rows only) ----
    loss_mask = df[TARGET_CLF] == 1
    X_loss = df.loc[loss_mask, pruned_feats]
    reg_explainer = shap.TreeExplainer(regressor)
    reg_shap_values = reg_explainer.shap_values(X_loss)
    reg_base = float(reg_explainer.expected_value)
    reg_pred = np.clip(regressor.predict(X_loss), 0, 100)

    reg_importance = global_importance(reg_shap_values, pruned_feats, "Stage 2 regressor (severity, loss-event rows)")
    reg_plot_path = save_summary_plot(reg_shap_values, X_loss, "shap_summary_regressor.png",
                                       "SHAP summary -- severity drivers (loss-event rows)")

    loss_positions = np.where(loss_mask.values)[0]
    index_map = {orig: i for i, orig in enumerate(loss_positions)}
    reg_shap_bundle = {"values": reg_shap_values, "base": reg_base, "index_map": index_map}

    # ---- Save global attribution artifacts ----
    global_out = {
        "classifier_threshold_illustrative": clf_threshold,
        "classifier_mean_abs_shap": clf_importance.to_dict(),
        "classifier_base_value": clf_base,
        "regressor_mean_abs_shap": reg_importance.to_dict(),
        "regressor_base_value": reg_base,
        "n_features": len(pruned_feats),
        "features": pruned_feats,
    }
    with open(f"{OUT_DIR}/stage4_global_attribution.json", "w") as f:
        json.dump(global_out, f, indent=2)

    # ---- TESTS: per-claim explanations for a handful of representative rows ----
    print("\n" + "=" * 78)
    print("TEST: per-claim attribution payloads (for Stage 5 LLM explainer)")
    print("=" * 78)

    rng = np.random.default_rng(7)
    test_cases = {}

    # Case A: a true positive with high actual severity (worst real event)
    tp_idx = df.loc[loss_mask].sort_values(TARGET_REG, ascending=False).index[:1]
    # Case B: a false positive (if any) -- predicted event, no actual loss
    fp_candidates = np.where((clf_proba >= clf_threshold) & (df[TARGET_CLF].values == 0))[0]
    # Case C: a true negative, randomly sampled
    tn_candidates = np.where((clf_proba < clf_threshold) & (df[TARGET_CLF].values == 0))[0]
    # Case D: a missed event (false negative), if any
    fn_candidates = np.where((clf_proba < clf_threshold) & (df[TARGET_CLF].values == 1))[0]

    def pos_of(label_idx):
        return df.index.get_loc(label_idx) if not isinstance(label_idx, (int, np.integer)) else label_idx

    picks = {
        "A_worst_actual_loss_event": pos_of(tp_idx[0]),
        "B_false_positive": int(rng.choice(fp_candidates)) if len(fp_candidates) else None,
        "C_true_negative_sample": int(rng.choice(tn_candidates)) if len(tn_candidates) else None,
        "D_missed_event_false_negative": int(rng.choice(fn_candidates)) if len(fn_candidates) else None,
    }

    for label, idx in picks.items():
        if idx is None:
            print(f"\n--- {label}: none found in this run ---")
            continue
        payload = explain_claim(idx, df, pruned_feats, clf_shap, clf_base, clf_proba,
                                 clf_threshold, reg_shap_bundle, reg_base, reg_pred, top_k=5)
        test_cases[label] = payload
        print(f"\n--- {label} ---  (row {idx}: {payload['district']} / {payload['crop']} / {payload['year']})")
        print(f"  P(loss event) = {payload['loss_event_probability']:.3f}  "
              f"(predicted={payload['predicted_loss_event']}, actual={bool(payload['actual_loss_event'])})")
        print("  Top risk drivers:")
        for d in payload["top_risk_drivers"]:
            print(f"    {d['feature']:<28} value={d['value']!s:<12} SHAP={d['shap_contribution']:+.4f}  ({d['direction']})")
        if payload.get("predicted_severity_pct") is not None:
            print(f"  Severity: predicted={payload['predicted_severity_pct']:.1f}%  actual={payload['actual_severity_pct']:.1f}%")
            print("  Top severity drivers:")
            for d in payload["top_severity_drivers"]:
                print(f"    {d['feature']:<28} value={d['value']!s:<12} SHAP={d['shap_contribution']:+.4f}  ({d['direction']})")

    with open(f"{OUT_DIR}/stage4_sample_claim_explanations.json", "w") as f:
        json.dump(test_cases, f, indent=2, default=str)

    print("\n" + "=" * 78)
    print("Saved artifacts:")
    print(f"  {OUT_DIR}/stage4_global_attribution.json")
    print(f"  {OUT_DIR}/stage4_sample_claim_explanations.json")
    print(f"  {clf_plot_path}")
    print(f"  {reg_plot_path}")
    print("Done.")
