"""
Experiment C — Predict Yield Deviation / Climate-Induced Yield Loss
==================================================================

Goal
----
Instead of predicting absolute yield directly, this experiment asks:

    "Given a crop's normal/baseline yield in a district,
     can environmental conditions explain the deviation
     from that normal?"

This is more closely aligned with the eventual parametric
insurance objective.

Pipeline
--------
1. Load the prepared 2009-2015 dataset.
2. Keep positive-yield observations.
3. Build a district + crop baseline yield using TRAIN YEARS ONLY.
4. Calculate:
       yield_anomaly = actual_yield - baseline_yield

   and:
       yield_loss_pct = (baseline_yield - actual_yield)
                        / baseline_yield * 100

5. Train XGBoost to predict yield anomaly using:
       - environmental features
       - climate/NDVI anomalies
       - crop/district identity
       - geography
       - year

6. Compare against a simple zero-anomaly baseline.
7. Evaluate on 2014 validation and untouched 2015 test data.
8. Produce:
       - anomaly metrics
       - loss-percentage metrics
       - actual vs predicted yield
       - actual vs predicted yield anomaly
       - feature importance
       - 2015 prediction table

Important
---------
The yield baseline is calculated ONLY from 2009-2013 training
observations. Validation/test years are never used to construct
the baseline.

Required packages:
    pip install pandas numpy scikit-learn xgboost matplotlib joblib
"""

from pathlib import Path
import warnings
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


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path("tn_crop_yield_model_ready_2009_2015.csv")
OUTPUT_DIR = Path("experiment_c_yield_deviation")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "yield_kg_per_ha"

TRAIN_YEARS = list(range(2009, 2014))
VALID_YEAR = 2014
TEST_YEAR = 2015

RANDOM_STATE = 42


# ============================================================
# 2. LOAD + BASIC CLEANING
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}"
    )

df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

required = [
    "district",
    "crop",
    "year",
    TARGET
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

df = df.drop_duplicates().copy()

for col in ["district", "crop"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
    )

df["year"] = pd.to_numeric(
    df["year"],
    errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(
    subset=["year", TARGET]
).copy()

df["year"] = df["year"].astype(int)

# Remove invalid negative yields.
df = df[df[TARGET] >= 0].copy()

# Keep 2009-2015.
df = df[
    df["year"].between(2009, 2015)
].copy()

# First experiment: conditional yield model.
# Zero yield means the crop was not cultivated/reported.
df = df[df[TARGET] > 0].copy()

print("=" * 70)
print("DATA")
print("=" * 70)
print("Positive-yield rows:", len(df))
print("\nRows by crop:")
print(df["crop"].value_counts().sort_index())


# ============================================================
# 3. BUILD TRAINING-ONLY BASELINE YIELD
# ============================================================
#
# Baseline:
#
#     average historical yield for
#     (district, crop)
#
# calculated ONLY from 2009-2013.
#
# This represents the expected/normal yield before considering
# the current year's climate conditions.
# ============================================================

train_df = df[
    df["year"].isin(TRAIN_YEARS)
].copy()

baseline = (
    train_df
    .groupby(["district", "crop"])[TARGET]
    .mean()
    .reset_index()
    .rename(
        columns={
            TARGET: "baseline_yield_kg_per_ha"
        }
    )
)

df = df.merge(
    baseline,
    on=["district", "crop"],
    how="left"
)

# Rows without a training baseline cannot be used safely.
missing_baseline = df[
    "baseline_yield_kg_per_ha"
].isna().sum()

if missing_baseline:
    print(
        "\nRows removed because no training baseline exists:",
        missing_baseline
    )

df = df.dropna(
    subset=["baseline_yield_kg_per_ha"]
).copy()


# ============================================================
# 4. CREATE YIELD ANOMALY + LOSS TARGETS
# ============================================================

# Positive means yield was ABOVE normal.
# Negative means yield was BELOW normal.

df["yield_anomaly_kg_per_ha"] = (
    df[TARGET]
    - df["baseline_yield_kg_per_ha"]
)

# Positive means yield loss.
# Negative means yield was above normal.

df["yield_loss_pct"] = (
    (
        df["baseline_yield_kg_per_ha"]
        - df[TARGET]
    )
    / df["baseline_yield_kg_per_ha"]
) * 100.0


# ============================================================
# 5. DEFINE FEATURES
# ============================================================
#
# We want to explain deviations from normal using environmental
# information, while also allowing the model to know crop and
# district identity.
#
# IMPORTANT:
# baseline_yield is NOT included as an input feature.
#
# The baseline is used only to construct the target.
# This keeps the experiment focused on:
#
#       environmental conditions
#                    ↓
#            yield deviation
#
# Crop/district are retained as context.
# ============================================================

features = [

    # Context
    "district",
    "crop",
    "year",
    "latitude",
    "longitude",

    # Satellite
    "ndvi_mean",
    "ndvi_max",
    "ndvi_min",
    "evi_mean",
    "ndvi_good_fraction",

    # Climate
    "rainfall_total_mm",
    "temp_mean",
    "temp_max_mean",
    "temp_min_mean",
    "rh_mean",

    # Environmental anomalies
    "ndvi_mean_anomaly",
    "rainfall_total_mm_anomaly",
    "temp_mean_anomaly",
    "temp_max_mean_anomaly",
    "temp_min_mean_anomaly",
    "rh_mean_anomaly"
]

missing_features = [
    c for c in features
    if c not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X = df[features].copy()

# Primary target:
# predict deviation from normal yield.
y = df["yield_anomaly_kg_per_ha"].copy()


# ============================================================
# 6. TIME SPLIT
# ============================================================

train_mask = df["year"].isin(TRAIN_YEARS)
valid_mask = df["year"] == VALID_YEAR
test_mask = df["year"] == TEST_YEAR

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_valid = X.loc[valid_mask]
y_valid = y.loc[valid_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

print("\n" + "=" * 70)
print("TIME SPLIT")
print("=" * 70)
print("Train:", len(X_train))
print("Validation:", len(X_valid))
print("Test:", len(X_test))


# ============================================================
# 7. PREPROCESSING
# ============================================================

categorical_features = [
    c for c in ["district", "crop"]
    if c in features
]

numeric_features = [
    c for c in features
    if c not in categorical_features
]

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "onehot",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])

# Fit preprocessing ONLY on training data.
X_train_p = preprocessor.fit_transform(X_train)

X_valid_p = preprocessor.transform(X_valid)

X_test_p = preprocessor.transform(X_test)

feature_names = (
    preprocessor
    .get_feature_names_out()
)

print(
    "\nProcessed feature count:",
    len(feature_names)
)


# ============================================================
# 8. XGBOOST
# ============================================================

model = XGBRegressor(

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

model.fit(
    X_train_p,
    y_train,

    eval_set=[
        (X_train_p, y_train),
        (X_valid_p, y_valid)
    ],

    verbose=False
)


# ============================================================
# 9. METRICS
# ============================================================

def regression_metrics(
    y_true,
    y_pred
):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return mae, rmse, r2


def print_metrics(
    name,
    y_true,
    y_pred
):

    mae, rmse, r2 = regression_metrics(
        y_true,
        y_pred
    )

    print(
        f"{name:<15} | "
        f"MAE={mae:10.2f} | "
        f"RMSE={rmse:10.2f} | "
        f"R2={r2:8.4f}"
    )

    return {
        "split": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# 10. PREDICT YIELD ANOMALY
# ============================================================

pred_train_anomaly = model.predict(
    X_train_p
)

pred_valid_anomaly = model.predict(
    X_valid_p
)

pred_test_anomaly = model.predict(
    X_test_p
)

print("\n" + "=" * 70)
print("YIELD ANOMALY MODEL")
print("=" * 70)

results = []

results.append(
    print_metrics(
        "Train",
        y_train,
        pred_train_anomaly
    )
)

results.append(
    print_metrics(
        "Validation",
        y_valid,
        pred_valid_anomaly
    )
)

results.append(
    print_metrics(
        "Test 2015",
        y_test,
        pred_test_anomaly
    )
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "yield_anomaly_metrics.csv",
    index=False
)


# ============================================================
# 11. ZERO-ANOMALY BASELINE
# ============================================================
#
# A very important baseline:
#
# "Always assume the crop achieves its normal yield."
#
# Therefore:
#
#     predicted anomaly = 0
#
# If XGBoost cannot beat this, our environmental model isn't
# useful.
# ============================================================

zero_train = np.zeros(len(y_train))

zero_valid = np.zeros(len(y_valid))

zero_test = np.zeros(len(y_test))

baseline_results = []

baseline_results.append({
    "split": "Train",
    "MAE": mean_absolute_error(
        y_train,
        zero_train
    ),
    "RMSE": np.sqrt(
        mean_squared_error(
            y_train,
            zero_train
        )
    ),
    "R2": r2_score(
        y_train,
        zero_train
    )
})

baseline_results.append({
    "split": "Validation",
    "MAE": mean_absolute_error(
        y_valid,
        zero_valid
    ),
    "RMSE": np.sqrt(
        mean_squared_error(
            y_valid,
            zero_valid
        )
    ),
    "R2": r2_score(
        y_valid,
        zero_valid
    )
})

baseline_results.append({
    "split": "Test 2015",
    "MAE": mean_absolute_error(
        y_test,
        zero_test
    ),
    "RMSE": np.sqrt(
        mean_squared_error(
            y_test,
            zero_test
        )
    ),
    "R2": r2_score(
        y_test,
        zero_test
    )
})

baseline_df = pd.DataFrame(
    baseline_results
)

baseline_df.to_csv(
    OUTPUT_DIR / "zero_anomaly_baseline.csv",
    index=False
)

print("\n" + "=" * 70)
print("ZERO-ANOMALY BASELINE")
print("=" * 70)

print(
    baseline_df.round(3).to_string(
        index=False
    )
)


# ============================================================
# 12. RECONSTRUCT PREDICTED ABSOLUTE YIELD
# ============================================================
#
# Model predicts:
#
#     predicted anomaly
#
# Therefore:
#
#     predicted yield =
#         baseline yield + predicted anomaly
# ============================================================

test_output = df.loc[
    test_mask,
    [
        "district",
        "crop",
        "year",
        TARGET,
        "baseline_yield_kg_per_ha",
        "yield_anomaly_kg_per_ha",
        "yield_loss_pct"
    ]
].copy()

test_output[
    "predicted_yield_anomaly_kg_per_ha"
] = pred_test_anomaly

test_output[
    "predicted_yield_kg_per_ha"
] = (
    test_output[
        "baseline_yield_kg_per_ha"
    ]
    + test_output[
        "predicted_yield_anomaly_kg_per_ha"
    ]
)

# Yield cannot physically be negative.
test_output[
    "predicted_yield_kg_per_ha"
] = test_output[
    "predicted_yield_kg_per_ha"
].clip(lower=0)


# ============================================================
# 13. CALCULATE PREDICTED LOSS %
# ============================================================

test_output[
    "predicted_yield_loss_pct"
] = (
    (
        test_output[
            "baseline_yield_kg_per_ha"
        ]
        -
        test_output[
            "predicted_yield_kg_per_ha"
        ]
    )
    /
    test_output[
        "baseline_yield_kg_per_ha"
    ]
) * 100

test_output.to_csv(
    OUTPUT_DIR / "2015_yield_loss_predictions.csv",
    index=False
)


# ============================================================
# 14. ABSOLUTE-YIELD METRICS
# ============================================================
#
# This lets us compare the anomaly model with the original
# absolute-yield model.
# ============================================================

actual_test_yield = test_output[
    TARGET
]

predicted_test_yield = test_output[
    "predicted_yield_kg_per_ha"
]

yield_mae = mean_absolute_error(
    actual_test_yield,
    predicted_test_yield
)

yield_rmse = np.sqrt(
    mean_squared_error(
        actual_test_yield,
        predicted_test_yield
    )
)

yield_r2 = r2_score(
    actual_test_yield,
    predicted_test_yield
)

print("\n" + "=" * 70)
print("RECONSTRUCTED 2015 ABSOLUTE YIELD")
print("=" * 70)

print(
    f"MAE  = {yield_mae:.2f} kg/ha"
)

print(
    f"RMSE = {yield_rmse:.2f} kg/ha"
)

print(
    f"R2   = {yield_r2:.4f}"
)


# ============================================================
# 15. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_
})

importance = (
    importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\n" + "=" * 70)
print("TOP 20 FEATURES")
print("=" * 70)

print(
    importance
    .head(20)
    .round(5)
    .to_string(index=False)
)


# ============================================================
# 16. ACTUAL VS PREDICTED YIELD
# ============================================================

plt.figure(
    figsize=(7, 7)
)

plt.scatter(
    actual_test_yield,
    predicted_test_yield,
    alpha=0.7
)

low = min(
    actual_test_yield.min(),
    predicted_test_yield.min()
)

high = max(
    actual_test_yield.max(),
    predicted_test_yield.max()
)

plt.plot(
    [low, high],
    [low, high],
    linestyle="--"
)

plt.xlabel(
    "Actual Yield (kg/ha)"
)

plt.ylabel(
    "Predicted Yield (kg/ha)"
)

plt.title(
    "2015 Actual vs Predicted Yield"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "actual_vs_predicted_yield_2015.png",
    dpi=160
)

plt.close()


# ============================================================
# 17. ACTUAL VS PREDICTED YIELD ANOMALY
# ============================================================

plt.figure(
    figsize=(7, 7)
)

plt.scatter(
    test_output[
        "yield_anomaly_kg_per_ha"
    ],
    test_output[
        "predicted_yield_anomaly_kg_per_ha"
    ],
    alpha=0.7
)

low = min(
    test_output[
        "yield_anomaly_kg_per_ha"
    ].min(),
    test_output[
        "predicted_yield_anomaly_kg_per_ha"
    ].min()
)

high = max(
    test_output[
        "yield_anomaly_kg_per_ha"
    ].max(),
    test_output[
        "predicted_yield_anomaly_kg_per_ha"
    ].max()
)

plt.plot(
    [low, high],
    [low, high],
    linestyle="--"
)

plt.xlabel(
    "Actual Yield Anomaly (kg/ha)"
)

plt.ylabel(
    "Predicted Yield Anomaly (kg/ha)"
)

plt.title(
    "2015 Actual vs Predicted Yield Anomaly"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "actual_vs_predicted_anomaly_2015.png",
    dpi=160
)

plt.close()


# ============================================================
# 18. FEATURE IMPORTANCE PLOT
# ============================================================

top = (
    importance
    .head(15)
    .sort_values("importance")
)

plt.figure(
    figsize=(9, 6)
)

plt.barh(
    top["feature"],
    top["importance"]
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Top Environmental / Context Features"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "feature_importance.png",
    dpi=160
)

plt.close()


# ============================================================
# 19. SAVE MODEL + PREPROCESSOR
# ============================================================

joblib.dump(
    model,
    OUTPUT_DIR /
    "yield_anomaly_xgboost_model.joblib"
)

joblib.dump(
    preprocessor,
    OUTPUT_DIR /
    "yield_anomaly_preprocessor.joblib"
)


# ============================================================
# 20. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT C COMPLETE")
print("=" * 70)

print(
    """
The model predicts:

    yield anomaly =
        actual yield - normal district/crop yield

Then:

    predicted yield =
        baseline yield + predicted anomaly

This is closer to the eventual insurance problem because
insurance cares about abnormal yield loss rather than merely
the absolute yield level.
"""
)

print(
    "Output directory:",
    OUTPUT_DIR.resolve()
)

print("\nSaved files:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):
    print(
        " ",
        file.name
    )
