import pandas as pd
from pathlib import Path

# ---------------------------------------
# Paths
# ---------------------------------------

RAW_FILE = Path("data/raw/goes_electron.csv")

OUTPUT_FILE = Path("data/processed/goes_processed.csv")

print("Loading GOES Electron Dataset...")

df = pd.read_csv(RAW_FILE)

# ---------------------------------------
# Rename Columns
# ---------------------------------------

df.rename(
    columns={
        "time_tag": "datetime",
        "flux": "Electron_Flux",
        "energy": "Energy_Channel",
        "satellite": "GOES_Satellite"
    },
    inplace=True
)

# ---------------------------------------
# Datetime
# ---------------------------------------

df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

df["datetime"] = df["datetime"].dt.tz_localize(None)

# ---------------------------------------
# Sort
# ---------------------------------------

df.sort_values(
    "datetime",
    inplace=True
)

# ---------------------------------------
# Remove Duplicates
# ---------------------------------------

df.drop_duplicates(
    subset=["datetime", "Energy_Channel"],
    inplace=True
)

# ---------------------------------------
# Missing Values
# ---------------------------------------

df["Electron_Flux"] = (
    df["Electron_Flux"]
    .interpolate()
    .bfill()
    .ffill()
)

# ---------------------------------------
# Save
# ---------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nGOES Dataset Parsed Successfully!")

print(df.head())

print("\nShape:", df.shape)

print("\nSaved ->", OUTPUT_FILE)