import pandas as pd
from pathlib import Path

print("Loading datasets...")

# -----------------------------
# Load datasets
# -----------------------------

omni = pd.read_csv(
    "data/processed/omni_processed.csv",
    parse_dates=["datetime"]
)

goes = pd.read_csv(
    "data/processed/goes_processed.csv",
    parse_dates=["datetime"]
)

flare = pd.read_csv(
    "data/processed/flare_processed.csv",
    parse_dates=["datetime"]
)

# -----------------------------
# Resample GOES
# -----------------------------

goes = (
    goes
    .set_index("datetime")
    .resample("1h")
    .mean(numeric_only=True)
    .reset_index()
)

# -----------------------------
# Prepare Flare
# -----------------------------

flare["Flare_Occurred"] = 1

flare = (
    flare[["datetime","Flare_Occurred"]]
    .set_index("datetime")
    .resample("1h")
    .max()
    .fillna(0)
    .reset_index()
)

# -----------------------------
# Merge
# -----------------------------

merged = omni.merge(

    goes,

    on="datetime",

    how="left"

)

merged = merged.merge(

    flare,

    on="datetime",

    how="left"

)

merged["Flare_Occurred"] = (

    merged["Flare_Occurred"]

    .fillna(0)

)

# -----------------------------
# Fill Missing GOES

# -----------------------------

merged = merged.ffill()

merged = merged.bfill()

# -----------------------------
# Save
# -----------------------------

Path("data/merged").mkdir(

    parents=True,

    exist_ok=True

)

merged.to_csv(

    "data/merged/space_weather_master.csv",

    index=False

)

print()

print("Master Dataset Created!")

print()

print(merged.head())

print()

print(merged.shape)