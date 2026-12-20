"""
run_pipeline.py -- Model -> SHAP -> LLM, end to end, for one chosen row.
================================================================================
Usage:
    python run_pipeline.py                # runs on row 453 (Erode/Chickpea/2012)
    python run_pipeline.py --row 1886      # runs on any row index you choose
    python run_pipeline.py --list          # prints a few interesting row indices to try

Requires the other 3 files in the SAME folder:
    TN_matched_modeling_ready_2000_2023.csv
    final_extended_model.py
    stage4_shap_attribution.py
    stage5_llm_explainer.py
"""
import argparse
import json
import os
import numpy as np
import xgboost as xgb

try:
    from dotenv import load_dotenv
    load_dotenv()   # reads a .env file in the current folder (if present) into os.environ
except ImportError:
    pass  # python-dotenv not installed -- fall back to real environment variables only

from final_extended_model import (
    load_data, correlation_prune, ensemble_predict_proba, optimize_threshold,
    TARGET_CLF, TARGET_REG,
)
from stage4_shap_attribution import train_final_models, ensemble_shap_values, explain_claim
from stage5_llm_explainer import generate_explanations

CACHE_DIR = "model_cache"


def train_or_load_models(df, pruned_feats, clf_params, reg_params, cache_dir=CACHE_DIR, force_retrain=False):
    """Loads previously trained models from disk if a matching cache exists;
    otherwise trains once and saves. This is the actual fix for retraining
    on every single --row call: training now happens at most once per
    dataset/feature-set/hyperparameter combination, not once per explanation.

    The cache is invalidated automatically (retrains) if the feature list
    changes -- e.g. if you edit the CSV or correlation_prune's threshold --
    so you never silently explain a row using a model trained on a different
    feature set.
    """
    meta_path = os.path.join(cache_dir, "meta.json")
    cache_valid = False
    if not force_retrain and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("pruned_feats") == pruned_feats and meta.get("clf_params") == clf_params \
           and meta.get("reg_params") == reg_params:
            cache_valid = True

    if cache_valid:
        print(f"Loading cached models from '{cache_dir}/' (skipping training)...")
        k = meta["k"]
        classifiers = []
        for i in range(k):
            clf = xgb.XGBClassifier()
            clf.load_model(os.path.join(cache_dir, f"stage1_classifier_{i}.json"))
            classifiers.append(clf)
        regressor = xgb.XGBRegressor()
        regressor.load_model(os.path.join(cache_dir, "stage2_regressor.json"))
        return classifiers, regressor, k

    print("No matching cached model found -- training (this happens once)...")
    classifiers, regressor, k = train_final_models(df, pruned_feats, clf_params, reg_params)

    os.makedirs(cache_dir, exist_ok=True)
    for i, clf in enumerate(classifiers):
        clf.save_model(os.path.join(cache_dir, f"stage1_classifier_{i}.json"))
    regressor.save_model(os.path.join(cache_dir, "stage2_regressor.json"))
    with open(meta_path, "w") as f:
        json.dump({"pruned_feats": pruned_feats, "clf_params": clf_params,
                   "reg_params": reg_params, "k": k}, f, indent=2)
    print(f"Saved trained models to '{cache_dir}/' for reuse by future runs.")
    return classifiers, regressor, k


def main(row_idx: int, force_retrain: bool = False):
    print("Loading data...")
    df, feature_cols = load_data()
    pruned_feats = correlation_prune(df, feature_cols)

    n_pos, n_neg = int(df[TARGET_CLF].sum()), int(len(df) - df[TARGET_CLF].sum())
    spw = n_neg / n_pos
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
    classifiers, regressor, k = train_or_load_models(df, pruned_feats, clf_params, reg_params,
                                                       force_retrain=force_retrain)

    print("Computing SHAP (Stage 4)...")
    X_all = df[pruned_feats]
    clf_shap, clf_base = ensemble_shap_values(classifiers, X_all)
    clf_proba = ensemble_predict_proba(classifiers, X_all)
    clf_threshold, _ = optimize_threshold(df[TARGET_CLF].values, clf_proba)

    loss_mask = df[TARGET_CLF] == 1
    import shap
    reg_explainer = shap.TreeExplainer(regressor)
    X_loss = df.loc[loss_mask, pruned_feats]
    reg_shap_values = reg_explainer.shap_values(X_loss)
    reg_base = float(reg_explainer.expected_value)
    reg_pred = np.clip(regressor.predict(X_loss), 0, 100)
    loss_positions = np.where(loss_mask.values)[0]
    index_map = {orig: i for i, orig in enumerate(loss_positions)}
    reg_shap_bundle = {"values": reg_shap_values, "base": reg_base, "index_map": index_map}

    # Severity prediction for EVERY row, not just actual loss-event rows --
    # needed so the soft-gated payout below is computable for any queried
    # row, matching what final_extended_model.py's own demo does.
    full_severity_pred = np.clip(regressor.predict(df[pruned_feats]), 0, 100)

    payload = explain_claim(row_idx, df, pruned_feats, clf_shap, clf_base, clf_proba,
                             clf_threshold, reg_shap_bundle, reg_base, reg_pred, top_k=5,
                             full_severity_pred=full_severity_pred, margin=0.10)

    print(f"\nRow {row_idx}: {payload['district']} / {payload['crop']} / {payload['year']}")
    print(f"P(loss event)={payload['loss_event_probability']:.3f}  threshold={clf_threshold:.2f}  "
          f"predicted_severity={payload.get('predicted_severity_pct')}")
    print(f"PAYOUT (soft-gated, the actual fix): {payload.get('payout_pct')}%   "
          f"[old hard-gate flag was: predicted_loss_event={payload['predicted_loss_event']}]")

    print("\nCalling LLM (Stage 5)...")
    result = generate_explanations(payload, df, pruned_feats)

    print("\n" + "=" * 78)
    print("TECHNICAL DEBUG TABLE")
    print("=" * 78)
    print(result["severity_table"].to_string(index=False))
    print("\nAnomaly flags:")
    for f in result["anomalies"]:
        print(" -", f)

    print("\n" + "=" * 78)
    if result.get("farmer_explanation"):
        print("FARMER EXPLANATION:\n", result["farmer_explanation"])
        print("\nTECHNICAL INTERPRETATION:\n", result["technical_interpretation"])
    else:
        print(result["note"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", type=int, default=453, help="Row index to explain")
    parser.add_argument("--retrain", action="store_true",
                         help="Force retraining even if a matching cached model exists "
                              "(use after changing the CSV or the hyperparameters in this script)")
    args = parser.parse_args()
    main(args.row, force_retrain=args.retrain)
