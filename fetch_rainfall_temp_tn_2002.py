"""
Download daily rainfall & temperature for Tamil Nadu districts, year 2002,
from NASA POWER API (no login/API key required).

Output: one CSV per district in ./tn_2002_climate/, plus a combined
tn_2002_climate_combined.csv with a 'district' column.

--- GOOGLE COLAB ---
No auth needed (public API). Just paste this whole script into a cell
and run it, or upload the .py file and run:
    !python fetch_rainfall_temp_tn_2002.py
Files land in /content/tn_2002_climate/ — download them from the Colab
file browser (folder icon on the left) or zip and download:
    !zip -r tn_2002_climate.zip tn_2002_climate
    from google.colab import files
    files.download("tn_2002_climate.zip")

--- LOCAL ---
    pip install requests pandas --break-system-packages
    python fetch_rainfall_temp_tn_2002.py
"""

import requests
import pandas as pd
import time
import os

# Approximate centroid lat/lon for Tamil Nadu districts (as of ~2002 boundaries,
# before several districts were split post-2002). Adjust/add as needed.
TN_DISTRICTS = {
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Cuddalore": (11.7480, 79.7714),
    "Dharmapuri": (12.1211, 78.1582),
    "Dindigul": (10.3673, 77.9803),
    "Erode": (11.3410, 77.7172),
    "Kanchipuram": (12.8342, 79.7036),
    "Kanyakumari": (8.0883, 77.5385),
    "Karur": (10.9601, 78.0766),
    "Madurai": (9.9252, 78.1198),
    "Nagapattinam": (10.7672, 79.8449),
    "Namakkal": (11.2189, 78.1677),
    "Nilgiris": (11.4916, 76.7337),
    "Perambalur": (11.2342, 78.8807),
    "Pudukkottai": (10.3833, 78.8001),
    "Ramanathapuram": (9.3639, 78.8395),
    "Salem": (11.6643, 78.1460),
    "Sivaganga": (9.8433, 78.4809),
    "Thanjavur": (10.7870, 79.1378),
    "Theni": (10.0104, 77.4768),
    "Thoothukudi": (8.7642, 78.1348),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Tirunelveli": (8.7139, 77.7567),
    "Tiruvallur": (13.1439, 79.9089),
    "Tiruvannamalai": (12.2253, 79.0747),
    "Vellore": (12.9165, 79.1325),
    "Villupuram": (11.9401, 79.4861),
    "Virudhunagar": (9.5680, 77.9624),
}

START_DATE = "20020101"
END_DATE = "20021231"

PARAMETERS = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M"  # rainfall, temp avg/max/min, humidity

BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

OUT_DIR = "tn_2002_climate"
os.makedirs(OUT_DIR, exist_ok=True)

all_dfs = []

for district, (lat, lon) in TN_DISTRICTS.items():
    print(f"Fetching {district} ({lat}, {lon}) ...")
    params = {
        "parameters": PARAMETERS,
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()["properties"]["parameter"]

        df = pd.DataFrame(data)
        df.index.name = "date"
        df.reset_index(inplace=True)
        df["district"] = district
        df["latitude"] = lat
        df["longitude"] = lon

        df.to_csv(f"{OUT_DIR}/{district}_2002.csv", index=False)
        all_dfs.append(df)
        print(f"  -> saved {district}_2002.csv ({len(df)} rows)")

    except Exception as e:
        print(f"  !! failed for {district}: {e}")

    time.sleep(1)  # be polite to the API

if all_dfs:
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(f"{OUT_DIR}/tn_2002_climate_combined.csv", index=False)
    print(f"\nDone. Combined file: {OUT_DIR}/tn_2002_climate_combined.csv "
          f"({len(combined)} rows, {combined['district'].nunique()} districts)")
else:
    print("No data fetched — check your internet connection or the API status.")
