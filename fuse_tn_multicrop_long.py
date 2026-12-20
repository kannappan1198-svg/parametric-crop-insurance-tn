"""
Fuse NDVI + Climate + Multi-Crop Yield data into a LONG-FORMAT district-year-crop
table for the Tamil Nadu parametric insurance case study.

Why long format: NDVI/climate are fixed at 28 districts x 8 years = 224
district-years. To get meaningfully more training rows WITHOUT fabricating
data, we pool multiple crops as separate rows (each crop's yield under the
same district-year climate conditions is a real, distinct data point) rather
than one row per district-year with crops as separate columns.

Inputs:
  1. NVDI-02-MOD13Q1-061-results.csv                          -> MODIS NDVI, 28 districts, 2008-2016
  2. tn_2008_2016_climate_combined__1_.csv                    -> NASA POWER daily climate, 28 districts, 2008-2016
  3. main_merge__droped__merge__2___560_dist_1990-2015_.xls   -> ICRISAT unapportioned, 5 crops, exact districts
  4. ICRISAT-District_Level_Data.csv                          -> ICRISAT apportioned, 23 crops, 12 old/merged districts

Two yield "tracks" are combined:
  TRACK A ("exact"):        5 crops from file 3, true district-level match
  TRACK B ("parent_approx"): 9 more crops from file 4, mapped to modern districts
                             via historical parent-district splits. Sibling
                             districts that share one old parent (e.g. Salem /
                             Namakkal / Dharmapuri, all split from old Salem)
                             SHARE the same yield value for these crops.

Every row carries `yield_resolution` = "exact" or "parent_approx" so this
distinction stays visible downstream -- for any serious modeling, group any
train/test split by `yield_parent_district` for parent_approx rows to avoid
leaking the same yield value across train and test.

Output: tn_fused_long_multicrop_2008_2015.csv
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
NDVI_PATH = "NVDI-02-MOD13Q1-061-results.csv"
CLIMATE_PATH = "tn_2008_2016_climate_combined__1_.csv"
YIELD_A_PATH = "main_merge__droped__merge__2___560_dist_1990-2015_.xls"   # 5 crops, exact districts
YIELD_B_PATH = "ICRISAT-District_Level_Data.csv"                          # 23 crops, 12 old districts
OUTPUT_PATH = "tn_fused_long_multicrop_2008_2015.csv"

YEAR_START, YEAR_END = 2008, 2015

# Track A district name reconciliation (NDVI/climate name -> Track A file's name)
DISTRICT_MAP_A = {
    "Chennai": "Chennai", "Coimbatore": "Coimbatore", "Cuddalore": "South Arcot / Cuddalore",
    "Dharmapuri": "Dharmapuri", "Dindigul": "Dindigul Anna", "Erode": "Periyar (Erode)",
    "Kanchipuram": "Chengalpattu MGR / Kancheepuram", "Kanyakumari": "Kanyakumari", "Karur": "Karur",
    "Madurai": "Madurai", "Nagapattinam": "Nagapattinam", "Namakkal": "Namakkal",
    "Nilgiris": "The Nilgiris", "Perambalur": "Perambular", "Pudukkottai": "Pudukkottai",
    "Ramanathapuram": "Ramananthapuram", "Salem": "Salem", "Sivaganga": "Sivagangai / Pasumpon",
    "Thanjavur": "Thanjavur", "Theni": "Theni", "Thoothukudi": "Chidambanar / Toothukudi",
    "Tiruchirappalli": "Tiruchirapalli / Trichy", "Tirunelveli": "Thirunelveli",
    "Tiruvallur": "Thiruvallur", "Tiruvannamalai": "Thiruvannamalai", "Vellore": "North Arcot / Vellore",
    "Villupuram": "Villupuram", "Virudhunagar": "Virudhunagar / Kamarajar",
}
YIELD_A_TO_STD = {v: k for k, v in DISTRICT_MAP_A.items()}

# Track B crosswalk: modern district -> its historical parent (one of the 12 old districts)
# Based on documented TN district bifurcation history (e.g. Namakkal/Dharmapuri split from Salem 1996,
# Tiruvannamalai split from North Arcot 1989, Theni/Dindigul split from Madurai, etc.)
DISTRICT_TO_PARENT_B = {
    "Chennai": "Chengalpattu MGR / Kanchipuram", "Kanchipuram": "Chengalpattu MGR / Kanchipuram",
    "Tiruvallur": "Chengalpattu MGR / Kanchipuram",
    "Coimbatore": "Coimbatore", "Erode": "Coimbatore",
    "Nilgiris": "The Nilgiris",
    "Kanyakumari": "Kanyakumari",
    "Madurai": "Madurai", "Theni": "Madurai", "Dindigul": "Madurai",
    "Vellore": "North Arcot / Vellore", "Tiruvannamalai": "North Arcot / Vellore",
    "Ramanathapuram": "Ramananthapuram", "Virudhunagar": "Ramananthapuram", "Sivaganga": "Ramananthapuram",
    "Salem": "Salem", "Namakkal": "Salem", "Dharmapuri": "Salem",
    "Cuddalore": "South Arcot / Cuddalore", "Villupuram": "South Arcot / Cuddalore",
    "Tiruchirappalli": "Tiruchirapalli / Trichy", "Perambalur": "Tiruchirapalli / Trichy",
    "Karur": "Tiruchirapalli / Trichy", "Pudukkottai": "Tiruchirapalli / Trichy",
    "Thanjavur": "Thanjavur", "Nagapattinam": "Thanjavur",
    "Tirunelveli": "Thirunelveli", "Thoothukudi": "Thirunelveli",
}

# ===========================================================================
# 1. NDVI features (same as before)
# ===========================================================================
print("Loading NDVI...")
ndvi = pd.read_csv(NDVI_PATH)
NDVI_COL, EVI_COL, REL_COL = (
    "MOD13Q1_061__250m_16_days_NDVI",
    "MOD13Q1_061__250m_16_days_EVI",
    "MOD13Q1_061__250m_16_days_pixel_reliability",
)
ndvi["Date"] = pd.to_datetime(ndvi["Date"])
ndvi["year"], ndvi["month"] = ndvi["Date"].dt.year, ndvi["Date"].dt.month
ndvi_clean = ndvi[ndvi[REL_COL].isin([0, 1])].rename(columns={"ID": "district"})

annual_ndvi = ndvi_clean.groupby(["district", "year"]).agg(
    ndvi_mean=(NDVI_COL, "mean"), ndvi_max=(NDVI_COL, "max"),
    ndvi_min=(NDVI_COL, "min"), evi_mean=(EVI_COL, "mean"),
).reset_index()

kharif_ndvi = ndvi_clean[ndvi_clean["month"].between(6, 9)].groupby(["district", "year"]).agg(
    ndvi_kharif_mean=(NDVI_COL, "mean"), ndvi_kharif_max=(NDVI_COL, "max"),
).reset_index()

ndvi_features = annual_ndvi.merge(kharif_ndvi, on=["district", "year"], how="left")

# ===========================================================================
# 2. Climate features (same as before)
# ===========================================================================
print("Loading climate data...")
clim = pd.read_csv(CLIMATE_PATH)
clim["date"] = pd.to_datetime(clim["date"], format="%Y%m%d")
clim["year"], clim["month"] = clim["date"].dt.year, clim["date"].dt.month

annual_clim = clim.groupby(["district", "year"]).agg(
    rainfall_total_mm=("PRECTOTCORR", "sum"), temp_mean=("T2M", "mean"),
    temp_max=("T2M_MAX", "max"), temp_min=("T2M_MIN", "min"), rh_mean=("RH2M", "mean"),
).reset_index()

sw_clim = clim[clim["month"].between(6, 9)].groupby(["district", "year"]).agg(
    sw_monsoon_rainfall_mm=("PRECTOTCORR", "sum")
).reset_index()
ne_clim = clim[clim["month"].between(10, 12)].groupby(["district", "year"]).agg(
    ne_monsoon_rainfall_mm=("PRECTOTCORR", "sum")
).reset_index()

clim_features = annual_clim.merge(sw_clim, on=["district", "year"], how="left").merge(
    ne_clim, on=["district", "year"], how="left"
)

env_features = ndvi_features.merge(clim_features, on=["district", "year"], how="inner")

# ===========================================================================
# 3. TRACK A -- 5 crops, exact district match
# ===========================================================================
print("Loading Track A yield (exact-district, 5 crops)...")
yld_a = pd.read_excel(YIELD_A_PATH)
yld_a_tn = yld_a[
    (yld_a["State Name"].astype(str).str.strip().str.lower() == "tamil nadu")
    & (yld_a["Year"].between(YEAR_START, YEAR_END))
].copy()
yld_a_tn["district"] = yld_a_tn["Dist Name"].astype(str).str.strip().map(YIELD_A_TO_STD)
yld_a_tn = yld_a_tn.dropna(subset=["district"])

TRACK_A_CROPS = {
    "RICE": "Rice", "PEARL MILLET": "Pearl Millet", "CHICKPEA": "Chickpea",
    "GROUNDNUT": "Groundnut", "SUGARCANE": "Sugarcane",
}
rows_a = []
for prefix, crop_name in TRACK_A_CROPS.items():
    sub = yld_a_tn[["district", "Year", f"{prefix} AREA (1000 ha)",
                     f"{prefix} PRODUCTION (1000 tons)", f"{prefix} YIELD (Kg per ha)"]].copy()
    sub.columns = ["district", "year", "area_1000ha", "production_1000t", "yield_kg_ha"]
    sub["crop"] = crop_name
    sub["yield_resolution"] = "exact"
    sub["yield_parent_district"] = sub["district"]  # exact = own district
    rows_a.append(sub)
track_a = pd.concat(rows_a, ignore_index=True)

# ===========================================================================
# 4. TRACK B -- 9 more crops, parent-district approximation
# ===========================================================================
print("Loading Track B yield (parent-district approx, 9 crops)...")
yld_b = pd.read_csv(YIELD_B_PATH, low_memory=False)
yld_b_tn = yld_b[
    (yld_b["State Name"].str.strip().str.lower() == "tamil nadu")
    & (yld_b["Year"].between(YEAR_START, YEAR_END))
].copy()
yld_b_tn["parent_district"] = yld_b_tn["Dist Name"].astype(str).str.strip()

TRACK_B_CROPS = {
    "KHARIF SORGHUM": "Kharif Sorghum", "RABI SORGHUM": "Rabi Sorghum", "MAIZE": "Maize",
    "FINGER MILLET": "Finger Millet", "PIGEONPEA": "Pigeonpea", "MINOR PULSES": "Minor Pulses",
    "SESAMUM": "Sesamum", "CASTOR": "Castor", "SUNFLOWER": "Sunflower", "COTTON": "Cotton",
}

# Expand: for every modern district, look up its parent's yield for each Track B crop
parent_lookup = yld_b_tn.set_index(["parent_district", "Year"])

crosswalk_df = pd.DataFrame(
    [(d, p) for d, p in DISTRICT_TO_PARENT_B.items()], columns=["district", "parent_district"]
)
years_df = pd.DataFrame({"year": range(YEAR_START, YEAR_END + 1)})
grid = crosswalk_df.merge(years_df, how="cross")
grid = grid.merge(
    yld_b_tn.rename(columns={"Year": "year"}),
    left_on=["parent_district", "year"], right_on=["parent_district", "year"], how="left",
)

rows_b = []
for prefix, crop_name in TRACK_B_CROPS.items():
    area_col, prod_col, yield_col = (
        f"{prefix} AREA (1000 ha)", f"{prefix} PRODUCTION (1000 tons)", f"{prefix} YIELD (Kg per ha)"
    )
    sub = grid[["district", "year", "parent_district", area_col, prod_col, yield_col]].copy()
    sub.columns = ["district", "year", "yield_parent_district", "area_1000ha", "production_1000t", "yield_kg_ha"]
    sub["crop"] = crop_name
    sub["yield_resolution"] = "parent_approx"
    rows_b.append(sub)
track_b = pd.concat(rows_b, ignore_index=True)

# ===========================================================================
# 5. Combine tracks, clean, fuse with environment features
# ===========================================================================
yield_long = pd.concat([track_a, track_b], ignore_index=True)

# 0 / missing yield = crop not grown that district-year -> drop (not a real observation)
yield_long.loc[yield_long["yield_kg_ha"] == 0, "yield_kg_ha"] = np.nan
yield_long = yield_long.dropna(subset=["yield_kg_ha"])

fused_long = yield_long.merge(env_features, on=["district", "year"], how="inner")
fused_long = fused_long.sort_values(["crop", "district", "year"]).reset_index(drop=True)

col_order = [
    "district", "year", "crop", "yield_resolution", "yield_parent_district",
    "area_1000ha", "production_1000t", "yield_kg_ha",
    "ndvi_mean", "ndvi_max", "ndvi_min", "evi_mean", "ndvi_kharif_mean", "ndvi_kharif_max",
    "rainfall_total_mm", "sw_monsoon_rainfall_mm", "ne_monsoon_rainfall_mm",
    "temp_mean", "temp_max", "temp_min", "rh_mean",
]
fused_long = fused_long[col_order]
fused_long.to_csv(OUTPUT_PATH, index=False)

# ---------------------------------------------------------------------------
print(f"\n{'='*60}\nFINAL FUSED (LONG FORMAT) TABLE\n{'='*60}")
print(f"Total rows: {len(fused_long)}")
print(f"Columns: {fused_long.shape[1]}")
print(f"\nRows by resolution:\n{fused_long['yield_resolution'].value_counts()}")
print(f"\nRows by crop:\n{fused_long['crop'].value_counts()}")
print(f"\nDistricts: {fused_long['district'].nunique()}, Years: {sorted(fused_long['year'].unique())}")
print(f"\nSaved to {OUTPUT_PATH}")
