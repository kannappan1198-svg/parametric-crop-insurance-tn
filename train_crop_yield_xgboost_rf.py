"""
Tamil Nadu Crop Yield Prediction
Primary model: XGBoost
Comparison: Random Forest

Input:
    tn_crop_yield_model_ready_2009_2015.csv

Split:
    Train      = 2009-2013
    Validation = 2014
    Test       = 2015

The script:
1. Loads and cleans the prepared dataset.
2. Removes zero/negative-yield observations for the first
   conditional-yield regression experiment.
3. Performs a time-based split.
4. Imputes missing values using training data only.
5. One-hot encodes crop and district.
6. Trains Random Forest and XGBoost.
7. Compares validation performance.
8. Evaluates both on untouched 2015 test data.
9. Saves predictions, metrics, feature importance, plots,
   preprocessing pipeline, and models.

Install:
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = Path("tn_crop_yield_model_ready_2009_2015.csv")
OUTPUT_DIR = Path("model_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "yield_kg_per_ha"

TRAIN_YEARS = list(range(2009, 2014))
VALID_YEAR = 2014
TEST_YEAR = 2015
RANDOM_STATE = 42

# ============================================================
# 2. LOAD DATA
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH.resolve()}\n"
        "Put the CSV in the same directory as this script."
    )

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("DATA LOADED")
print("=" * 70)
print("Original shape:", df.shape)

# ============================================================
# 3. BASIC CLEANING
# ============================================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

required = ["district", "year", "crop", TARGET]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Remove exact duplicates.
before = len(df)
df = df.drop_duplicates().copy()
print("Duplicate rows removed:", before - len(df))

# Clean categorical columns.
for col in ["district", "crop"]:
    df[col] = df[col].astype(str).str.strip()

# Convert target/year.
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

# Remove rows without target/year.
df = df.dropna(subset=["year", TARGET]).copy()
df["year"] = df["year"].astype(int)

# Remove impossible negative yields.
negative = (df[TARGET] < 0).sum()
if negative:
    print("Negative-yield rows removed:", negative)
    df = df[df[TARGET] >= 0].copy()

# Keep only our modeling period.
df = df[df["year"].between(2009, 2015)].copy()

print("Shape after cleaning:", df.shape)

# ============================================================
# 4. POSITIVE-YIELD DATASET
# ============================================================
#
# For the first regression experiment, zero yield is treated
# as "crop not cultivated/reported" rather than a normal
# continuous yield value.
#
# Later we can build a separate cultivation/failure model if
# required.
# ============================================================

positive_df = df[df[TARGET] > 0].copy()

print("\n" + "=" * 70)
print("POSITIVE-YIELD DATA")
print("=" * 70)
print("Rows:", len(positive_df))
print("Zero-yield rows excluded:", (df[TARGET] == 0).sum())
print("\nRows per crop:")
print(positive_df["crop"].value_counts().sort_index())

# ============================================================
# 5. FEATURES
# ============================================================

candidate_features = [
    # Geography / crop / time
    "district",
    "crop",
    "year",
    "latitude",
    "longitude",

    # Seasonal satellite features
    "ndvi_mean",
    "ndvi_max",
    "ndvi_min",
    "evi_mean",
    "ndvi_good_fraction",

    # Seasonal climate features
    "rainfall_total_mm",
    "temp_mean",
    "temp_max_mean",
    "temp_min_mean",
    "rh_mean",

    # District/crop anomaly features
    "ndvi_mean_anomaly",
    "rainfall_total_mm_anomaly",
    "temp_mean_anomaly",
    "temp_max_mean_anomaly",
    "temp_min_mean_anomaly",
    "rh_mean_anomaly",
]

feature_columns = [
    c for c in candidate_features
    if c in positive_df.columns
]

if not feature_columns:
    raise ValueError("No model features found.")

X = positive_df[feature_columns].copy()
y = positive_df[TARGET].copy()

print("\nFeatures:")
for c in feature_columns:
    print("  ", c)

# ============================================================
# 6. TIME-BASED SPLIT
# ============================================================

train_mask = positive_df["year"].isin(TRAIN_YEARS)
valid_mask = positive_df["year"] == VALID_YEAR
test_mask = positive_df["year"] == TEST_YEAR

X_train = X.loc[train_mask].copy()
y_train = y.loc[train_mask].copy()

X_valid = X.loc[valid_mask].copy()
y_valid = y.loc[valid_mask].copy()

X_test = X.loc[test_mask].copy()
y_test = y.loc[test_mask].copy()

print("\n" + "=" * 70)
print("TIME SPLIT")
print("=" * 70)
print(f"Train      : {len(X_train)} rows ({TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]})")
print(f"Validation : {len(X_valid)} rows ({VALID_YEAR})")
print(f"Test       : {len(X_test)} rows ({TEST_YEAR})")

# ============================================================
# 7. PREPROCESSING
# ============================================================
#
# Median/mode imputation is learned ONLY from training data.
# One-hot encoding is fitted ONLY on training data.
# Tree models do not need StandardScaler.
# ============================================================

categorical_features = [
    c for c in ["district", "crop"]
    if c in feature_columns
]

numeric_features = [
    c for c in feature_columns
    if c not in categorical_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

X_train_p = preprocessor.fit_transform(X_train)
X_valid_p = preprocessor.transform(X_valid)
X_test_p = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

print("\nProcessed feature count:", len(feature_names))

# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate(model_name, model, X_data, y_data, split_name):
    pred = model.predict(X_data)

    mae = mean_absolute_error(y_data, pred)
    rmse = np.sqrt(mean_squared_error(y_data, pred))
    r2 = r2_score(y_data, pred)

    print(
        f"{model_name:<18} | {split_name:<12} | "
        f"MAE={mae:10.2f} | "
        f"RMSE={rmse:10.2f} | "
        f"R2={r2:8.4f}"
    )

    return {
        "model": model_name,
        "split": split_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# ============================================================
# 9. NAIVE BASELINE
# ============================================================

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train_p, y_train)

results = []

results.append(
    evaluate("Mean Baseline", baseline, X_train_p, y_train, "Train")
)

results.append(
    evaluate("Mean Baseline", baseline, X_valid_p, y_valid, "Validation")
)

# ============================================================
# 10. RANDOM FOREST
# ============================================================

rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(X_train_p, y_train)

results.append(
    evaluate("Random Forest", rf, X_train_p, y_train, "Train")
)

results.append(
    evaluate("Random Forest", rf, X_valid_p, y_valid, "Validation")
)

# ============================================================
# 11. XGBOOST - PRIMARY MODEL
# ============================================================
#
# Conservative settings because the dataset is relatively small.
# ============================================================

xgb = XGBRegressor(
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

xgb.fit(
    X_train_p,
    y_train,
    eval_set=[
        (X_train_p, y_train),
        (X_valid_p, y_valid)
    ],
    verbose=False
)

results.append(
    evaluate("XGBoost", xgb, X_train_p, y_train, "Train")
)

results.append(
    evaluate("XGBoost", xgb, X_valid_p, y_valid, "Validation")
)

# ============================================================
# 12. VALIDATION COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

validation_results = (
    results_df[results_df["split"] == "Validation"]
    .sort_values("RMSE")
    .reset_index(drop=True)
)

print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)
print(
    validation_results[
        ["model", "MAE", "RMSE", "R2"]
    ].round(3).to_string(index=False)
)

results_df.to_csv(
    OUTPUT_DIR / "validation_and_training_results.csv",
    index=False
)

# Select based ONLY on validation RMSE.
best_name = validation_results.iloc[0]["model"]

if best_name == "XGBoost":
    best_model = xgb
elif best_name == "Random Forest":
    best_model = rf
else:
    best_model = baseline

print("\nSelected model:", best_name)

# ============================================================
# 13. FINAL 2015 TEST
# ============================================================
#
# 2015 has not been used for model selection.
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST - 2015")
print("=" * 70)

test_results = []

test_results.append(
    evaluate("Random Forest", rf, X_test_p, y_test, "Test 2015")
)

test_results.append(
    evaluate("XGBoost", xgb, X_test_p, y_test, "Test 2015")
)

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "final_test_results_2015.csv",
    index=False
)

# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

if best_name in ["XGBoost", "Random Forest"]:

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": best_model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("TOP 20 FEATURES")
    print("=" * 70)
    print(importance.head(20).round(5).to_string(index=False))

    top = importance.head(15).sort_values("importance")

    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title(f"Top 15 Feature Importances - {best_name}")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=160
    )
    plt.close()

# ============================================================
# 15. 2015 ACTUAL VS PREDICTED
# ============================================================

test_pred = best_model.predict(X_test_p)

prediction_df = positive_df.loc[
    test_mask,
    ["district", "crop", "year", TARGET]
].copy()

prediction_df["predicted_yield_kg_per_ha"] = test_pred
prediction_df["absolute_error"] = (
    prediction_df[TARGET]
    - prediction_df["predicted_yield_kg_per_ha"]
).abs()

prediction_df.to_csv(
    OUTPUT_DIR / "test_predictions_2015.csv",
    index=False
)

plt.figure(figsize=(7, 7))
plt.scatter(
    prediction_df[TARGET],
    prediction_df["predicted_yield_kg_per_ha"],
    alpha=0.7
)

low = min(
    prediction_df[TARGET].min(),
    prediction_df["predicted_yield_kg_per_ha"].min()
)
high = max(
    prediction_df[TARGET].max(),
    prediction_df["predicted_yield_kg_per_ha"].max()
)

plt.plot(
    [low, high],
    [low, high],
    linestyle="--"
)

plt.xlabel("Actual Yield (kg/ha)")
plt.ylabel("Predicted Yield (kg/ha)")
plt.title(f"Actual vs Predicted - 2015 Test - {best_name}")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted_2015.png",
    dpi=160
)
plt.close()

# ============================================================
# 16. SAVE MODELS AND PREPROCESSOR
# ============================================================

joblib.dump(
    preprocessor,
    OUTPUT_DIR / "preprocessor.joblib"
)

joblib.dump(
    rf,
    OUTPUT_DIR / "random_forest_model.joblib"
)

joblib.dump(
    xgb,
    OUTPUT_DIR / "xgboost_model.joblib"
)

# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)

print("Modeling rows:", len(positive_df))
print("Training rows:", len(X_train))
print("Validation rows:", len(X_valid))
print("Test rows:", len(X_test))
print("Processed features:", len(feature_names))
print("Selected model:", best_name)

print("\nSaved outputs:")
for f in sorted(OUTPUT_DIR.iterdir()):
    print(" ", f)

print("\nImportant:")
print("1. Split is chronological, not random.")
print("2. 2015 is kept untouched until final evaluation.")
print("3. Imputation is learned from training data only.")
print("4. Crop and district are one-hot encoded.")
print("5. No scaling is required for tree models.")
print("6. Zero-yield rows are excluded from this first conditional-yield model.")
