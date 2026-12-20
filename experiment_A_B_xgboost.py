import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

DATA_PATH = Path("tn_crop_yield_model_ready_2009_2015.csv")
OUT = Path("experiment_ab_outputs")
OUT.mkdir(exist_ok=True)

TARGET = "yield_kg_per_ha"
TRAIN_YEARS = range(2009, 2014)
VALID_YEAR = 2014
TEST_YEAR = 2015
RANDOM_STATE = 42

# ---------- Load + clean ----------
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH.resolve()}")

df = pd.read_csv(DATA_PATH)
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(" ", "_", regex=False))

required = ["district", "crop", "year", TARGET]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.drop_duplicates().copy()
for c in ["district", "crop"]:
    df[c] = df[c].astype(str).str.strip()

df["year"] = pd.to_numeric(df["year"], errors="coerce")
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=["year", TARGET]).copy()
df["year"] = df["year"].astype(int)
df = df[(df["year"].between(2009, 2015)) & (df[TARGET] > 0)].copy()

print("=" * 70)
print("DATA")
print("=" * 70)
print("Positive-yield rows:", len(df))
print(df["crop"].value_counts().sort_index())

# ---------- Feature groups ----------
# A: how much can be predicted from identity/location alone?
FEATURES_A = [
    "district", "crop", "latitude", "longitude", "year"
]

# B: how much can be predicted from environmental information?
FEATURES_B = [
    "year",
    "ndvi_mean", "ndvi_max", "ndvi_min", "evi_mean",
    "ndvi_good_fraction",
    "rainfall_total_mm", "temp_mean", "temp_max_mean",
    "temp_min_mean", "rh_mean",
    "ndvi_mean_anomaly", "rainfall_total_mm_anomaly",
    "temp_mean_anomaly", "temp_max_mean_anomaly",
    "temp_min_mean_anomaly", "rh_mean_anomaly"
]

def make_model():
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=3,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=0.05,
        reg_lambda=2.0,
        gamma=0.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )

def metric_row(name, split, y, pred):
    mae = mean_absolute_error(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    r2 = r2_score(y, pred)
    print(f"{name:<28} | {split:<12} | MAE={mae:9.2f} | RMSE={rmse:9.2f} | R2={r2:7.4f}")
    return {"experiment": name, "split": split,
            "MAE": mae, "RMSE": rmse, "R2": r2}

def run(name, features):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing features: {missing}")

    X = df[features].copy()
    y = df[TARGET].copy()

    tr = df["year"].isin(TRAIN_YEARS)
    va = df["year"].eq(VALID_YEAR)
    te = df["year"].eq(TEST_YEAR)

    Xtr, ytr = X.loc[tr], y.loc[tr]
    Xva, yva = X.loc[va], y.loc[va]
    Xte, yte = X.loc[te], y.loc[te]

    cat = [c for c in ["district", "crop"] if c in features]
    num = [c for c in features if c not in cat]

    transformers = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num)
    ]
    if cat:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]),
            cat
        ))

    prep = ColumnTransformer(transformers=transformers)
    Xtrp = prep.fit_transform(Xtr)
    Xvap = prep.transform(Xva)
    Xtep = prep.transform(Xte)

    model = make_model()
    model.fit(Xtrp, ytr, eval_set=[(Xtrp, ytr), (Xvap, yva)], verbose=False)

    results = [
        metric_row(name, "Train", ytr, model.predict(Xtrp)),
        metric_row(name, "Validation", yva, model.predict(Xvap)),
        metric_row(name, "Test 2015", yte, model.predict(Xtep))
    ]

    pred = model.predict(Xtep)
    p = df.loc[te, ["district", "crop", "year", TARGET]].copy()
    p["predicted_yield_kg_per_ha"] = pred
    p["absolute_error"] = (p[TARGET] - pred).abs()

    tag = name.lower().replace(" ", "_").replace("-", "")
    p.to_csv(OUT / f"{tag}_predictions_2015.csv", index=False)

    imp = pd.DataFrame({
        "feature": prep.get_feature_names_out(),
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    imp.to_csv(OUT / f"{tag}_feature_importance.csv", index=False)

    joblib.dump(model, OUT / f"{tag}_model.joblib")
    joblib.dump(prep, OUT / f"{tag}_preprocessor.joblib")

    plt.figure(figsize=(7, 7))
    plt.scatter(p[TARGET], p["predicted_yield_kg_per_ha"], alpha=0.7)
    lo = min(p[TARGET].min(), p["predicted_yield_kg_per_ha"].min())
    hi = max(p[TARGET].max(), p["predicted_yield_kg_per_ha"].max())
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel("Actual Yield (kg/ha)")
    plt.ylabel("Predicted Yield (kg/ha)")
    plt.title(f"{name} - 2015 Test")
    plt.tight_layout()
    plt.savefig(OUT / f"{tag}_actual_vs_predicted.png", dpi=160)
    plt.close()

    return results

results = run("Experiment A - Identity Only", FEATURES_A)
results += run("Experiment B - Environmental Only", FEATURES_B)

results = pd.DataFrame(results)
results.to_csv(OUT / "experiment_A_B_results.csv", index=False)

print("\n" + "=" * 70)
print("VALIDATION COMPARISON")
print("=" * 70)
print(results[results.split == "Validation"]
      [["experiment", "MAE", "RMSE", "R2"]]
      .sort_values("RMSE").round(3).to_string(index=False))

print("\n" + "=" * 70)
print("FINAL 2015 TEST COMPARISON")
print("=" * 70)
print(results[results.split == "Test 2015"]
      [["experiment", "MAE", "RMSE", "R2"]]
      .sort_values("RMSE").round(3).to_string(index=False))

print("\nInterpretation:")
print("A = crop/district/geography/year only.")
print("B = NDVI/EVI/climate/anomalies/year only.")
print("Compare the 2015 test results to see whether predictive power")
print("comes mainly from crop/district identity or environmental signals.")
print("\nOutputs:", OUT.resolve())
