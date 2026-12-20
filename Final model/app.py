"""
app.py -- Gradio UI for the parametric insurance pipeline (for panel demo)
================================================================================
Two ways to generate an explanation:

  Tab 1 "Explain an existing row"  -- pick any row index (0-2707) from the
      real dataset. Shows the real outcome alongside the model's prediction.

  Tab 2 "Enter custom values"      -- type in district/crop/climate values
      yourself (a hypothetical claim) and see what the model + SHAP + LLM
      would say, with no "actual outcome" to compare against since it's
      not a real historical row.

Both tabs show: classifier probability, predicted severity, the ACTUAL
payout (soft-gated -- the fix from final_extended_model.py), the SHAP debug
table, anomaly flags, and BOTH LLM outputs (farmer explanation + technical
interpretation) side by side.

Run:
    python app.py
Then open the local URL it prints (usually http://127.0.0.1:7860).

Requires GROQ_API_KEY (via .env or environment variable) for the LLM
outputs -- without it, everything else still displays, with a note instead
of the LLM text.
"""
import numpy as np
import pandas as pd
import gradio as gr
import xgboost as xgb
import shap

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from final_extended_model import (
    load_data, correlation_prune, ensemble_predict_proba, optimize_threshold,
    apply_payout_tiers, compute_payout_soft_gate, PAYOUT_TIERS,
    TARGET_CLF, TARGET_REG,
)
from stage4_shap_attribution import train_final_models, ensemble_shap_values
from stage5_llm_explainer import generate_explanations
from run_pipeline import train_or_load_models, CACHE_DIR

# --------------------------------------------------------------------------
# One-time setup: load data, train-or-load cached models, compute the
# auto threshold. Happens once when the app starts, NOT on every click.
# --------------------------------------------------------------------------
print("Starting up -- loading data and models (this happens once)...")
DF, FEATURE_COLS = load_data()
PRUNED_FEATS = correlation_prune(DF, FEATURE_COLS)

_n_pos, _n_neg = int(DF[TARGET_CLF].sum()), int(len(DF) - DF[TARGET_CLF].sum())
_spw = _n_neg / _n_pos
CLF_PARAMS = {
    "n_estimators": 250, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.85, "colsample_bytree": 0.8, "min_child_weight": 3,
    "objective": "binary:logistic", "tree_method": "hist",
    "enable_categorical": True, "random_state": 42,
    "eval_metric": "logloss", "scale_pos_weight": _spw,
}
REG_PARAMS = {
    "n_estimators": 180, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.85, "colsample_bytree": 0.8, "min_child_weight": 3,
    "objective": "reg:squarederror", "tree_method": "hist",
    "enable_categorical": True, "random_state": 42,
}

CLASSIFIERS, REGRESSOR, _K = train_or_load_models(DF, PRUNED_FEATS, CLF_PARAMS, REG_PARAMS, cache_dir=CACHE_DIR)

_all_proba = ensemble_predict_proba(CLASSIFIERS, DF[PRUNED_FEATS])
AUTO_THRESHOLD, AUTO_F1 = optimize_threshold(DF[TARGET_CLF].values, _all_proba)
DISTRICTS = list(DF["district"].cat.categories)
CROPS = list(DF["crop"].cat.categories)
NUMERIC_FEATS = [f for f in PRUNED_FEATS if f not in ("district", "crop")]
FEATURE_DEFAULTS = {f: float(DF[f].median()) for f in NUMERIC_FEATS}
print(f"Ready. Auto F1-optimal threshold={AUTO_THRESHOLD:.2f} (F1={AUTO_F1:.3f}). "
      f"{len(DF)} rows loaded, {len(PRUNED_FEATS)} features.")


# --------------------------------------------------------------------------
# Core explain function -- works for EITHER an existing row OR a custom
# dict of feature values. This is the one place prediction+SHAP+payout
# logic lives for the UI, so both tabs stay consistent with each other.
# --------------------------------------------------------------------------
def build_feature_row(feature_values: dict) -> pd.DataFrame:
    """feature_values must have all of PRUNED_FEATS as keys. Builds a
    single-row DataFrame with district/crop as categoricals matching the
    training data's categories (required for XGBoost's categorical split
    handling to work correctly on new/custom input)."""
    row = {}
    for f in PRUNED_FEATS:
        row[f] = [feature_values[f]]
    X = pd.DataFrame(row)
    X["district"] = pd.Categorical(X["district"], categories=DISTRICTS)
    X["crop"] = pd.Categorical(X["crop"], categories=CROPS)
    return X[PRUNED_FEATS]


def explain(feature_values: dict, threshold: float, margin: float,
            actual_severity: float = None, actual_loss_event: int = None, year=None):
    """Runs the full chain -- predict, SHAP, payout, LLM -- for one row of
    feature values (whether from the real dataset or typed in by hand)."""
    X_row = build_feature_row(feature_values)

    proba = float(ensemble_predict_proba(CLASSIFIERS, X_row)[0])
    clf_shap, clf_base = ensemble_shap_values(CLASSIFIERS, X_row)

    reg_explainer = shap.TreeExplainer(REGRESSOR)
    reg_shap_values = reg_explainer.shap_values(X_row)
    reg_base = float(reg_explainer.expected_value)
    severity_pred = float(np.clip(REGRESSOR.predict(X_row), 0, 100)[0])

    payout_fraction = float(compute_payout_soft_gate(
        np.array([proba]), np.array([severity_pred]), threshold, margin=margin)[0])

    feat_vals = {f: feature_values[f] for f in PRUNED_FEATS}
    clf_contribs = sorted(zip(PRUNED_FEATS, clf_shap[0]), key=lambda t: abs(t[1]), reverse=True)[:5]
    sev_contribs = sorted(zip(PRUNED_FEATS, reg_shap_values[0]), key=lambda t: abs(t[1]), reverse=True)[:5]

    payload = {
        "district": feature_values["district"], "crop": feature_values["crop"], "year": year,
        "loss_event_probability": round(proba, 4),
        "predicted_loss_event": bool(proba >= threshold),
        "actual_loss_event": actual_loss_event if actual_loss_event is not None else 0,
        "classifier_base_rate": round(clf_base, 4),
        "top_risk_drivers": [
            {"feature": f, "value": feat_vals[f], "shap_contribution": round(float(v), 4),
             "direction": "increases risk" if v > 0 else "decreases risk"}
            for f, v in clf_contribs
        ],
        "predicted_severity_pct": round(severity_pred, 2),
        "severity_base_value": round(reg_base, 2),
        "top_severity_drivers": [
            {"feature": f, "value": feat_vals[f], "shap_contribution": round(float(v), 4),
             "direction": "increases severity" if v > 0 else "decreases severity"}
            for f, v in sev_contribs
        ],
        "payout_pct": round(payout_fraction * 100, 1),
        "payout_mode": "soft_gate",
        "payout_gate_margin": margin,
    }
    if actual_severity is not None:
        payload["actual_severity_pct"] = round(actual_severity, 2)

    result = generate_explanations(payload, DF, PRUNED_FEATS)
    return payload, result


def format_summary(payload):
    lines = [
        f"**District / Crop:** {payload['district']} / {payload['crop']}",
        f"**P(loss event):** {payload['loss_event_probability']:.3f}   "
        f"(hard-gate flag only: predicted_loss_event={payload['predicted_loss_event']})",
        f"**Predicted severity:** {payload['predicted_severity_pct']:.1f}%",
    ]
    if "actual_severity_pct" in payload:
        lines.append(f"**Actual severity (real historical data):** {payload['actual_severity_pct']:.1f}%")
    lines.append(f"## PAYOUT (soft-gated, the real decision): {payload['payout_pct']:.1f}%")
    return "\n\n".join(lines)


def format_table(records):
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["shap_contribution"] = df["shap_contribution"].round(4)
    return df[["feature", "value", "shap_contribution", "direction"]]


# --------------------------------------------------------------------------
# Gradio callbacks
# --------------------------------------------------------------------------
def explain_existing_row(row_idx, threshold, margin):
    row_idx = int(row_idx)
    row = DF.iloc[row_idx]
    feature_values = {f: row[f] for f in PRUNED_FEATS}
    payload, result = explain(
        feature_values, threshold, margin,
        actual_severity=float(row[TARGET_REG]), actual_loss_event=int(row[TARGET_CLF]),
        year=int(row["year"]) if "year" in row else None,
    )
    farmer_text = result.get("farmer_explanation") or result.get("note", "(LLM not configured)")
    tech_text = result.get("technical_interpretation") or result.get("note", "(LLM not configured)")
    anomalies = "\n".join(f"- {a}" for a in result["anomalies"]) or "(none triggered)"
    risk_tbl = format_table(payload["top_risk_drivers"])
    sev_tbl = format_table(payload["top_severity_drivers"])
    return format_summary(payload), risk_tbl, sev_tbl, anomalies, farmer_text, tech_text


def explain_custom(district, crop, ndvi_annual_mean, ndvi_annual_max, ndvi_kharif_mean,
                    tmax_premonsoon_mean, precip_premonsoon_sum, precip_kharif_sum_monthly,
                    tmax_kharif_mean_monthly, precip_rabi_sum, tmax_rabi_mean,
                    kharif_dry_month_count, kharif_hot_month_count, SPI_6_kharif,
                    SPEI_6_kharif, SPI_12_annual, SPEI_12_annual, threshold, margin):
    feature_values = {
        "district": district, "crop": crop,
        "ndvi_annual_mean": ndvi_annual_mean, "ndvi_annual_max": ndvi_annual_max,
        "ndvi_kharif_mean": ndvi_kharif_mean, "tmax_premonsoon_mean": tmax_premonsoon_mean,
        "precip_premonsoon_sum": precip_premonsoon_sum, "precip_kharif_sum_monthly": precip_kharif_sum_monthly,
        "tmax_kharif_mean_monthly": tmax_kharif_mean_monthly, "precip_rabi_sum": precip_rabi_sum,
        "tmax_rabi_mean": tmax_rabi_mean, "kharif_dry_month_count": kharif_dry_month_count,
        "kharif_hot_month_count": kharif_hot_month_count, "SPI_6_kharif": SPI_6_kharif,
        "SPEI_6_kharif": SPEI_6_kharif, "SPI_12_annual": SPI_12_annual, "SPEI_12_annual": SPEI_12_annual,
    }
    payload, result = explain(feature_values, threshold, margin)
    farmer_text = result.get("farmer_explanation") or result.get("note", "(LLM not configured)")
    tech_text = result.get("technical_interpretation") or result.get("note", "(LLM not configured)")
    anomalies = "\n".join(f"- {a}" for a in result["anomalies"]) or "(none triggered)"
    risk_tbl = format_table(payload["top_risk_drivers"])
    sev_tbl = format_table(payload["top_severity_drivers"])
    return format_summary(payload), risk_tbl, sev_tbl, anomalies, farmer_text, tech_text


# --------------------------------------------------------------------------
# UI layout
# --------------------------------------------------------------------------
with gr.Blocks(title="Parametric Crop Insurance -- SHAP + LLM Explainer") as demo:
    gr.Markdown("# AI-Driven Explainable Parametric Insurance -- Demo")
    gr.Markdown(
        f"Two-stage XGBoost (loss-event classifier + severity regressor) -> SHAP attribution "
        f"-> soft-gated payout -> dual LLM explanation (farmer + technical).  "
        f"Auto threshold={AUTO_THRESHOLD:.2f}, F1={AUTO_F1:.3f}. {len(DF)} rows, {len(PRUNED_FEATS)} features."
    )

    with gr.Tabs():
        # ---------------- TAB 1: existing row ----------------
        with gr.Tab("Explain an existing row"):
            gr.Markdown("Pick any row from the real dataset (0 to 2707). Shows the real outcome too.")
            with gr.Row():
                row_idx_input = gr.Number(value=453, label="Row index", precision=0,
                                           minimum=0, maximum=len(DF) - 1)
                threshold_input_1 = gr.Slider(0.05, 0.99, value=AUTO_THRESHOLD, step=0.01, label="Classifier threshold")
                margin_input_1 = gr.Slider(0.0, 0.30, value=0.10, step=0.01, label="Soft-gate margin")
            run_btn_1 = gr.Button("Explain this row", variant="primary")

            summary_1 = gr.Markdown()
            with gr.Row():
                risk_table_1 = gr.Dataframe(label="Top risk (loss-event) drivers")
                sev_table_1 = gr.Dataframe(label="Top severity drivers")
            anomalies_1 = gr.Markdown(label="Anomaly flags")
            with gr.Row():
                farmer_box_1 = gr.Textbox(label="FARMER EXPLANATION", lines=6)
                tech_box_1 = gr.Textbox(label="TECHNICAL INTERPRETATION", lines=6)

            run_btn_1.click(
                explain_existing_row,
                inputs=[row_idx_input, threshold_input_1, margin_input_1],
                outputs=[summary_1, risk_table_1, sev_table_1, anomalies_1, farmer_box_1, tech_box_1],
            )

        # ---------------- TAB 2: custom values ----------------
        with gr.Tab("Enter custom values"):
            gr.Markdown("Type in a hypothetical claim's values. No 'actual outcome' shown -- this is a what-if.")
            with gr.Row():
                district_input = gr.Dropdown(DISTRICTS, value="Erode", label="district")
                crop_input = gr.Dropdown(CROPS, value="Chickpea", label="crop")
            gr.Markdown("**NDVI (vegetation health)**")
            with gr.Row():
                ndvi_annual_mean_in = gr.Number(value=FEATURE_DEFAULTS["ndvi_annual_mean"], label="ndvi_annual_mean")
                ndvi_annual_max_in = gr.Number(value=FEATURE_DEFAULTS["ndvi_annual_max"], label="ndvi_annual_max")
                ndvi_kharif_mean_in = gr.Number(value=FEATURE_DEFAULTS["ndvi_kharif_mean"], label="ndvi_kharif_mean")
            gr.Markdown("**Temperature**")
            with gr.Row():
                tmax_premonsoon_in = gr.Number(value=FEATURE_DEFAULTS["tmax_premonsoon_mean"], label="tmax_premonsoon_mean")
                tmax_kharif_in = gr.Number(value=FEATURE_DEFAULTS["tmax_kharif_mean_monthly"], label="tmax_kharif_mean_monthly")
                tmax_rabi_in = gr.Number(value=FEATURE_DEFAULTS["tmax_rabi_mean"], label="tmax_rabi_mean")
            gr.Markdown("**Rainfall**")
            with gr.Row():
                precip_premonsoon_in = gr.Number(value=FEATURE_DEFAULTS["precip_premonsoon_sum"], label="precip_premonsoon_sum")
                precip_kharif_in = gr.Number(value=FEATURE_DEFAULTS["precip_kharif_sum_monthly"], label="precip_kharif_sum_monthly")
                precip_rabi_in = gr.Number(value=FEATURE_DEFAULTS["precip_rabi_sum"], label="precip_rabi_sum")
            gr.Markdown("**Drought indices and month counts**")
            with gr.Row():
                spi6_in = gr.Number(value=FEATURE_DEFAULTS["SPI_6_kharif"], label="SPI_6_kharif")
                spei6_in = gr.Number(value=FEATURE_DEFAULTS["SPEI_6_kharif"], label="SPEI_6_kharif")
                spi12_in = gr.Number(value=FEATURE_DEFAULTS["SPI_12_annual"], label="SPI_12_annual")
                spei12_in = gr.Number(value=FEATURE_DEFAULTS["SPEI_12_annual"], label="SPEI_12_annual")
            with gr.Row():
                dry_count_in = gr.Number(value=FEATURE_DEFAULTS["kharif_dry_month_count"], label="kharif_dry_month_count", precision=0)
                hot_count_in = gr.Number(value=FEATURE_DEFAULTS["kharif_hot_month_count"], label="kharif_hot_month_count", precision=0)
                threshold_input_2 = gr.Slider(0.05, 0.99, value=AUTO_THRESHOLD, step=0.01, label="Classifier threshold")
                margin_input_2 = gr.Slider(0.0, 0.30, value=0.10, step=0.01, label="Soft-gate margin")

            run_btn_2 = gr.Button("Predict & Explain", variant="primary")

            summary_2 = gr.Markdown()
            with gr.Row():
                risk_table_2 = gr.Dataframe(label="Top risk (loss-event) drivers")
                sev_table_2 = gr.Dataframe(label="Top severity drivers")
            anomalies_2 = gr.Markdown(label="Anomaly flags")
            with gr.Row():
                farmer_box_2 = gr.Textbox(label="FARMER EXPLANATION", lines=6)
                tech_box_2 = gr.Textbox(label="TECHNICAL INTERPRETATION", lines=6)

            run_btn_2.click(
                explain_custom,
                inputs=[district_input, crop_input, ndvi_annual_mean_in, ndvi_annual_max_in, ndvi_kharif_mean_in,
                        tmax_premonsoon_in, precip_premonsoon_in, precip_kharif_in, tmax_kharif_in,
                        precip_rabi_in, tmax_rabi_in, dry_count_in, hot_count_in,
                        spi6_in, spei6_in, spi12_in, spei12_in, threshold_input_2, margin_input_2],
                outputs=[summary_2, risk_table_2, sev_table_2, anomalies_2, farmer_box_2, tech_box_2],
            )

if __name__ == "__main__":
    demo.launch()
