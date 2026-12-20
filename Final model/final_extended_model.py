"""
FINAL Environmental Stress Model -- extended dataset (2000-2023, dataful.in source)
================================================================================
Uses TN_matched_modeling_ready_2000_2023.csv: 2,708 rows, 24 years, 27 districts,
5 crops, LOWESS-detrended yield-loss target (9.3% positive rate), with SPI/SPEI
drought indices + engineered seasonal climate/NDVI features.

Feature policy (same rationale as the earlier 2000-2015 environmental model):
  KEPT: district, crop (legitimate spatial/agronomic anchors)
  EXCLUDED: year (a raw ordinal year let earlier models memorize which calendar
  years were bad rather than learning transferable climate signal); no fertilizer/
  crop-area/irrigation columns exist in this source anyway.
"""
import json
import math
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, confusion_matrix,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

#DATA_PATH = "/home/claude/TN_matched_modeling_ready_2000_2023.csv
DATA_PATH = "TN_matched_modeling_ready_2000_2023.csv"   # same folder as the script
TARGET_REG = "yield_loss_pct"
TARGET_CLF = "loss_event_20pct"
EXCLUDE = ["year", "area", "production", "trend_yield", "yield"]  # yield/trend_yield/area/production are all direct inputs to the yield_loss_pct target -- LEAKAGE if kept as features

PAYOUT_TIERS = [(70, 1.00), (50, 0.75), (35, 0.50), (20, 0.25), (0, 0.00)]


def apply_payout_tiers(severity_pct, tiers=PAYOUT_TIERS):
    """Map a single predicted severity value to a payout fraction (0-1) using
    the fixed 5-tier schedule. severity_pct can be a scalar or array-like."""
    severity_pct = np.asarray(severity_pct)
    payout = np.zeros_like(severity_pct, dtype=float)
    for cutoff, pct in sorted(tiers, key=lambda t: t[0]):
        payout = np.where(severity_pct >= cutoff, pct, payout)
    return payout


def compute_payout_hard_gate(proba, severity_pred, threshold, tiers=PAYOUT_TIERS):
    """ORIGINAL approach: a hard classifier cutoff. Any row with proba just
    under `threshold` gets a payout of exactly 0, however confident the
    severity regressor is and however close proba was to the cutoff. This is
    the behavior that produced the Erode/Chickpea/2012 false negative
    (proba=0.903, predicted severity=87.6%, payout=0%)."""
    proba = np.asarray(proba)
    triggered = proba >= threshold
    tier_payout = apply_payout_tiers(severity_pred, tiers)
    return np.where(triggered, tier_payout, 0.0)


def compute_payout_continuous(proba, severity_pred, tiers=PAYOUT_TIERS):
    """DIAGNOSTIC ONLY -- do not use for real payouts. Scales the tier payout
    by proba across the ENTIRE probability range with no gate at all. Kept
    here because it's instructive: measuring it shows why a naive "always
    continuous" fix is wrong. The severity regressor is trained ONLY on
    loss-event rows, so on the ~91% of rows that are clear non-events it
    extrapolates nonsense -- on this dataset, 99% of true-negative rows still
    get a predicted severity above the lowest 20% payout tier (mean ~36%).
    Multiplying that by even a small proba leaks payout across almost the
    whole portfolio. See compute_payout_soft_gate for the actual fix."""
    tier_payout = apply_payout_tiers(severity_pred, tiers)
    return np.asarray(proba) * tier_payout


def compute_payout_soft_gate(proba, severity_pred, threshold, margin=0.10, tiers=PAYOUT_TIERS):
    """ACTUAL FIX: keep the hard gate everywhere except a narrow band right at
    the decision threshold. Outside the band, behavior is identical to the
    original hard gate (0 payout when confidently negative, full tier payout
    when confidently positive) -- so the severity regressor's bad
    extrapolation on clear non-events never gets a chance to leak payout.
    Only inside [threshold - margin, threshold) does the payout ramp linearly
    from 0 to the full tier payout, proportional to how close proba is to
    the threshold. This is deliberately narrow: it only ever activates for
    rows the classifier was already unsure about (proba near the threshold),
    which is exactly the population the severity regressor was trained on
    (real or near-real loss events), not the confidently-safe majority."""
    proba = np.asarray(proba)
    tier_payout = apply_payout_tiers(severity_pred, tiers)
    payout = np.where(proba >= threshold, tier_payout, 0.0)
    in_band = (proba < threshold) & (proba >= threshold - margin)
    ramp_weight = (proba - (threshold - margin)) / margin  # 0 at band's far edge, 1 at threshold
    payout = np.where(in_band, ramp_weight * tier_payout, payout)
    return payout


def payout_error_report(y_bin_true, y_reg_true, proba, severity_pred, threshold, label, margin=0.10, tiers=PAYOUT_TIERS):
    """Compares hard-gated vs. continuous vs. soft-gated payout against the
    payout a farmer SHOULD have received (computed from the actual observed
    severity, only for rows that were actually loss events). Lower MAE =
    closer to the fair payout. `margin` controls the soft gate's ramp width
    and is now a real parameter (previously hardcoded), so it can be swept."""
    true_payout = np.where(y_bin_true == 1, apply_payout_tiers(y_reg_true, tiers), 0.0)
    hard_payout = compute_payout_hard_gate(proba, severity_pred, threshold, tiers)
    cont_payout = compute_payout_continuous(proba, severity_pred, tiers)
    soft_payout = compute_payout_soft_gate(proba, severity_pred, threshold, margin=margin, tiers=tiers)

    mae_hard = np.mean(np.abs(hard_payout - true_payout))
    mae_cont = np.mean(np.abs(cont_payout - true_payout))
    mae_soft = np.mean(np.abs(soft_payout - true_payout))

    # Focus specifically on "near-miss" rows: proba close to the threshold
    # but on the losing side -- exactly the Erode/Chickpea/2012 pattern.
    # Uses the same `margin` so the near-miss window matches the soft gate's
    # own band width.
    near_miss = (proba < threshold) & (proba >= threshold - margin) & (y_bin_true == 1)
    n_near_miss = int(near_miss.sum())
    near_miss_true = true_payout[near_miss].mean() if n_near_miss else float("nan")
    near_miss_hard = hard_payout[near_miss].mean() if n_near_miss else float("nan")
    near_miss_cont = cont_payout[near_miss].mean() if n_near_miss else float("nan")
    near_miss_soft = soft_payout[near_miss].mean() if n_near_miss else float("nan")

    print(f"\n--- Payout comparison: {label} (margin={margin:.2f}) ---")
    print(f"Mean absolute payout error vs. fair payout (lower=better), full portfolio:")
    print(f"  hard gate (original): {mae_hard:.4f}   naive continuous: {mae_cont:.4f}   soft gate (fix): {mae_soft:.4f}")
    print(f"Near-miss loss events only (proba within {margin:.2f} below threshold, {n_near_miss} rows):")
    print(f"  fair payout avg={near_miss_true:.3f}  hard-gate avg={near_miss_hard:.3f}  "
          f"naive-continuous avg={near_miss_cont:.3f}  soft-gate avg={near_miss_soft:.3f}")
    return {"margin": margin, "mae_hard": mae_hard, "mae_continuous": mae_cont, "mae_soft_gate": mae_soft,
            "n_near_miss": n_near_miss, "near_miss_fair_avg": near_miss_true,
            "near_miss_hard_avg": near_miss_hard, "near_miss_continuous_avg": near_miss_cont,
            "near_miss_soft_gate_avg": near_miss_soft}


def sweep_soft_gate_margin(y_bin_true, y_reg_true, proba, severity_pred, threshold,
                            margins=(0.05, 0.10, 0.15, 0.20, 0.25), tiers=PAYOUT_TIERS):
    """Runs payout_error_report across several margin widths so you can pick
    the point that best balances 'fixes the near-miss cliff' against
    'doesn't leak payout onto near-threshold true negatives'. A wider margin
    helps more near-miss loss events but widens the band where true
    negatives can also pick up a partial payout -- there's no single
    universally-correct value; it's an actuarial choice, not a modeling one.
    Returns a DataFrame sorted by margin for easy comparison/plotting."""
    rows = []
    for m in margins:
        rows.append(payout_error_report(y_bin_true, y_reg_true, proba, severity_pred,
                                         threshold, label=f"margin sweep", margin=m, tiers=tiers))
    return pd.DataFrame(rows)


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["district"] = df["district"].astype("category")
    df["crop"] = df["crop"].astype("category")
    feature_cols = [c for c in df.columns if c not in EXCLUDE + [TARGET_REG, TARGET_CLF]]
    return df, feature_cols


def correlation_prune(df, feature_cols, threshold=0.90):
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    corr = df[numeric_cols].corr().abs()
    to_drop = set()
    for i, c1 in enumerate(numeric_cols):
        if c1 in to_drop: continue
        for c2 in numeric_cols[i+1:]:
            if c2 in to_drop: continue
            if corr.loc[c1, c2] > threshold:
                to_drop.add(c2)
    kept = [c for c in feature_cols if c not in to_drop]
    print(f"Correlation pruning: dropped {sorted(to_drop)}")
    return kept


def stratified_k(y):
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return max(2, math.ceil(n_neg / max(n_pos, 1)))


def train_stratified_ensemble(X_train, y_train_bin, params, rng):
    pos_idx = np.where(y_train_bin.values == 1)[0]
    neg_idx = np.where(y_train_bin.values == 0)[0]
    k = stratified_k(y_train_bin)
    classifiers = []
    for chunk in np.array_split(rng.permutation(neg_idx), k):
        sub_idx = np.concatenate([pos_idx, chunk]); rng.shuffle(sub_idx)
        clf = xgb.XGBClassifier(**params)
        clf.fit(X_train.iloc[sub_idx], y_train_bin.iloc[sub_idx])
        classifiers.append(clf)
    return classifiers, k


def ensemble_predict_proba(classifiers, X):
    return np.column_stack([c.predict_proba(X)[:, 1] for c in classifiers]).mean(axis=1)


def optimize_threshold(y_true, proba):
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, t
    return best_t, best_f1


def grouped_cv(df, feature_cols, groups, clf_params, reg_params, n_splits=5):
    X = df[feature_cols]; y_bin = df[TARGET_CLF]; y_reg = df[TARGET_REG]
    gkf = GroupKFold(n_splits=n_splits)
    oof_proba = np.zeros(len(df)); oof_sev = np.full(len(df), np.nan)
    rng = np.random.default_rng(42)
    for tr_idx, va_idx in gkf.split(X, y_bin, groups):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_bin_tr, y_reg_tr = y_bin.iloc[tr_idx], y_reg.iloc[tr_idx]
        classifiers, _ = train_stratified_ensemble(X_tr, y_bin_tr, clf_params, rng)
        oof_proba[va_idx] = ensemble_predict_proba(classifiers, X_va)
        loss_mask_tr = y_bin_tr == 1
        reg = xgb.XGBRegressor(**reg_params)
        reg.fit(X_tr[loss_mask_tr], y_reg_tr[loss_mask_tr])
        oof_sev[va_idx] = np.clip(reg.predict(X_va), 0, 100)
    return oof_proba, oof_sev


def evaluate(y_bin_true, oof_proba, y_reg_true, oof_sev, label):
    best_t, best_f1 = optimize_threshold(y_bin_true, oof_proba)
    pred_bin = (oof_proba >= best_t).astype(int)
    prec = precision_score(y_bin_true, pred_bin, zero_division=0)
    rec = recall_score(y_bin_true, pred_bin, zero_division=0)
    cm = confusion_matrix(y_bin_true, pred_bin)
    loss_mask = y_bin_true == 1
    if loss_mask.sum() > 1:
        rmse = mean_squared_error(y_reg_true[loss_mask], oof_sev[loss_mask]) ** 0.5
        mae = mean_absolute_error(y_reg_true[loss_mask], oof_sev[loss_mask])
        r2 = r2_score(y_reg_true[loss_mask], oof_sev[loss_mask])
    else:
        rmse = mae = r2 = float("nan")
    print(f"\n=== {label} ===")
    print(f"F1={best_f1:.3f} (thr={best_t:.2f})  Precision={prec:.3f}  Recall={rec:.3f}")
    print(f"Confusion [[TN FP][FN TP]]: {cm.tolist()}")
    print(f"Severity: RMSE={rmse:.2f} MAE={mae:.2f} R2={r2:.3f}")
    return {"f1": best_f1, "threshold": best_t, "precision": prec, "recall": rec,
            "confusion_matrix": cm.tolist(), "rmse": rmse, "mae": mae, "r2": r2}


def chronological_holdout(df, feature_cols, groups, clf_params, reg_params, train_end_year=2018):
    train_mask = groups <= train_end_year
    test_mask = groups > train_end_year
    X, y_bin, y_reg = df[feature_cols], df[TARGET_CLF], df[TARGET_REG]
    rng = np.random.default_rng(42)
    classifiers, _ = train_stratified_ensemble(X[train_mask], y_bin[train_mask], clf_params, rng)
    proba_test = ensemble_predict_proba(classifiers, X[test_mask])
    loss_mask_tr = y_bin[train_mask] == 1
    reg = xgb.XGBRegressor(**reg_params)
    reg.fit(X[train_mask][loss_mask_tr], y_reg[train_mask][loss_mask_tr])
    sev_test = np.clip(reg.predict(X[test_mask]), 0, 100)
    print(f"\n[Chronological holdout: train<={train_end_year} ({train_mask.sum()} rows), "
          f"test {train_end_year+1}-2023 ({test_mask.sum()} rows, {int(y_bin[test_mask].sum())} events)]")
    return y_bin[test_mask].values, proba_test, y_reg[test_mask].values, sev_test


if __name__ == "__main__":
    df, feature_cols = load_data()
    print(f"Dataset: {len(df)} rows, years {df.year.min()}-{df.year.max()}, "
          f"positive rate {df[TARGET_CLF].mean()*100:.1f}%")
    pruned_feats = correlation_prune(df, feature_cols)
    print(f"Final features ({len(pruned_feats)}): {pruned_feats}")

    groups = df["year"]
    n_pos, n_neg = int(df[TARGET_CLF].sum()), int(len(df) - df[TARGET_CLF].sum())
    spw = n_neg / n_pos

    def objective(trial):
        clf_params = {
            "n_estimators": trial.suggest_int("clf_n_estimators", 100, 400),
            "max_depth": trial.suggest_int("clf_max_depth", 2, 5),
            "learning_rate": trial.suggest_float("clf_lr", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("clf_subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("clf_colsample", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("clf_min_child_weight", 1, 8),
            "objective": "binary:logistic", "tree_method": "hist",
            "enable_categorical": True, "random_state": 42,
            "eval_metric": "logloss", "scale_pos_weight": spw,
        }
        reg_params = {
            "n_estimators": trial.suggest_int("reg_n_estimators", 80, 300),
            "max_depth": trial.suggest_int("reg_max_depth", 2, 5),
            "learning_rate": trial.suggest_float("reg_lr", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("reg_subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("reg_colsample", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("reg_min_child_weight", 1, 8),
            "objective": "reg:squarederror", "tree_method": "hist",
            "enable_categorical": True, "random_state": 42,
        }
        oof_proba, _ = grouped_cv(df, pruned_feats, groups, clf_params, reg_params)
        _, f1 = optimize_threshold(df[TARGET_CLF].values, oof_proba)
        return f1

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=25, show_progress_bar=False)
    print(f"\nBest Optuna F1: {study.best_value:.3f}  Params: {study.best_params}")

    bp = study.best_params
    clf_params = {"n_estimators": bp["clf_n_estimators"], "max_depth": bp["clf_max_depth"],
                  "learning_rate": bp["clf_lr"], "subsample": bp["clf_subsample"],
                  "colsample_bytree": bp["clf_colsample"], "min_child_weight": bp["clf_min_child_weight"],
                  "objective": "binary:logistic", "tree_method": "hist", "enable_categorical": True,
                  "random_state": 42, "eval_metric": "logloss", "scale_pos_weight": spw}
    reg_params = {"n_estimators": bp["reg_n_estimators"], "max_depth": bp["reg_max_depth"],
                  "learning_rate": bp["reg_lr"], "subsample": bp["reg_subsample"],
                  "colsample_bytree": bp["reg_colsample"], "min_child_weight": bp["reg_min_child_weight"],
                  "objective": "reg:squarederror", "tree_method": "hist", "enable_categorical": True,
                  "random_state": 42}

    oof_proba, oof_sev = grouped_cv(df, pruned_feats, groups, clf_params, reg_params)
    res_grouped = evaluate(df[TARGET_CLF].values, oof_proba, df[TARGET_REG].values, oof_sev,
                            "FINAL (2000-2023, tuned) -- Grouped 5-fold CV")
    payout_grouped = payout_error_report(df[TARGET_CLF].values, df[TARGET_REG].values, oof_proba, oof_sev,
                                          res_grouped["threshold"], "Grouped 5-fold CV")

    print("\n" + "=" * 78)
    print("Soft-gate margin sweep (Grouped 5-fold CV) -- pick the margin that best")
    print("balances near-miss fairness against full-portfolio payout precision:")
    print("=" * 78)
    margin_sweep = sweep_soft_gate_margin(df[TARGET_CLF].values, df[TARGET_REG].values, oof_proba, oof_sev,
                                           res_grouped["threshold"])
    print(margin_sweep[["margin", "mae_hard", "mae_continuous", "mae_soft_gate",
                         "n_near_miss", "near_miss_fair_avg", "near_miss_soft_gate_avg"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    y_bin_t, proba_t, y_reg_t, sev_t = chronological_holdout(df, pruned_feats, groups, clf_params, reg_params, 2018)
    res_holdout = evaluate(y_bin_t, proba_t, y_reg_t, sev_t,
                            "FINAL (2000-2023, tuned) -- Chronological holdout 2019-2023")
    payout_holdout = payout_error_report(y_bin_t, y_reg_t, proba_t, sev_t,
                                          res_holdout["threshold"], "Chronological holdout 2019-2023")

    final_clf = xgb.XGBClassifier(**clf_params)
    final_clf.fit(df[pruned_feats], df[TARGET_CLF])
    imp = pd.Series(final_clf.feature_importances_, index=pruned_feats).sort_values(ascending=False)
    print("\nTop 15 features:\n", imp.head(15))

    rng = np.random.default_rng(42)
    final_classifiers, _ = train_stratified_ensemble(df[pruned_feats], df[TARGET_CLF], clf_params, rng)
    final_regressor = xgb.XGBRegressor(**reg_params)
    final_regressor.fit(df[pruned_feats][df[TARGET_CLF]==1], df.loc[df[TARGET_CLF]==1, TARGET_REG])
    final_classifiers[0].save_model("xgb_extended_stage1_classifier.json")
    final_regressor.save_model("xgb_extended_stage2_regressor.json")

    # ---- Concrete before/after: does decoupling actually fix known near-miss rows? ----
    # Predict severity for EVERY row (not just ones above threshold) using the final models --
    # this is the key change: severity is no longer gated behind the classifier's decision.
    final_proba_all = ensemble_predict_proba(final_classifiers, df[pruned_feats])
    final_severity_all = np.clip(final_regressor.predict(df[pruned_feats]), 0, 100)
    final_hard_payout = compute_payout_hard_gate(final_proba_all, final_severity_all, res_grouped["threshold"])
    final_soft_payout = compute_payout_soft_gate(final_proba_all, final_severity_all, res_grouped["threshold"], margin=0.10)

    demo_mask = (df["district"] == "Erode") & (df["crop"] == "Chickpea") & (df["year"] == 2012)
    if demo_mask.any():
        i = np.where(demo_mask.values)[0][0]
        print(f"\n--- Before/after demo: Erode / Chickpea / 2012 (actual severity={df[TARGET_REG].iloc[i]:.1f}%) ---")
        print(f"P(loss event)={final_proba_all[i]:.3f}  threshold={res_grouped['threshold']:.2f}  "
              f"predicted severity={final_severity_all[i]:.1f}%")
        print(f"OLD (hard-gated) payout: {final_hard_payout[i]*100:.1f}%")
        print(f"NEW (soft-gated) payout: {final_soft_payout[i]*100:.1f}%")

    with open("payout_calibration_extended.json","w") as f:
        json.dump({"payout_tiers": PAYOUT_TIERS, "stage1_threshold": res_grouped["threshold"],
                    "payout_mode": "soft_gate", "soft_gate_margin": 0.10, "payout_mode_note":
                    "Hard 0/1 gate everywhere except a 0.10-wide band just below the threshold, "
                    "where payout ramps linearly with proba instead of cliffing to 0. Full-range "
                    "continuous scaling (compute_payout_continuous) was tested and rejected: the "
                    "severity regressor, trained only on loss-event rows, extrapolates a mean ~36% "
                    "severity even on confidently-negative rows, so scaling it by proba across the "
                    "whole range leaked payout onto ~99% of true negatives. See "
                    "extended_model_results.json's payout_comparison_* for the measured trade-off.",
                    "features_used": pruned_feats, "best_hyperparams": bp}, f, indent=2)
    with open("extended_model_results.json","w") as f:
        json.dump({"grouped_cv": res_grouped, "chronological_holdout": res_holdout,
                    "payout_comparison_grouped_cv": payout_grouped,
                    "payout_comparison_chronological_holdout": payout_holdout,
                    "soft_gate_margin_sweep": margin_sweep.to_dict(orient="records"),
                    "best_hyperparams": bp, "n_features": len(pruned_feats), "features": pruned_feats,
                    "top_importance": imp.head(15).to_dict(), "scale_pos_weight": spw, "n_rows": len(df)}, f, indent=2)
    print("\nDone.")
