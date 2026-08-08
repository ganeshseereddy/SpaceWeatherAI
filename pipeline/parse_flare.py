import pandas as pd
from pathlib import Path

# ---------------------------------------
# Paths
# ---------------------------------------

RAW_FILE = Path("data/raw/solar_flare.csv")
OUTPUT_FILE = Path("data/processed/flare_processed.csv")

print("Loading Solar Flare Dataset...")

df = pd.read_csv(
    RAW_FILE,
    low_memory=False
)

# ---------------------------------------
# Convert timestamps
# ---------------------------------------

df["time"] = pd.to_datetime(df["time"])

df["start_time"] = pd.to_datetime(df["start_time"])

df["end_time"] = pd.to_datetime(df["end_time"])

# ---------------------------------------
# Rename columns
# ---------------------------------------

df.rename(
    columns={
        "time": "datetime",
        "flare_class": "Flare_Class",
        "xrsb_irrad": "Xray_Irradiance",
        "background_irrad": "Background_Irradiance",
        "active_region": "Active_Region"
    },
    inplace=True
)

# ---------------------------------------
# Keep only useful columns
# ---------------------------------------

df = df[[
    "datetime",
    "start_time",
    "end_time",
    "Flare_Class",
    "Xray_Irradiance",
    "Background_Irradiance",
    "Active_Region"
]]

# ---------------------------------------
# Sort
# ---------------------------------------

df.sort_values(
    "datetime",
    inplace=True
)

# ---------------------------------------
# Remove duplicates
# ---------------------------------------

df.drop_duplicates(
    subset="datetime",
    inplace=True
)

# ---------------------------------------
# Fill missing values
# ---------------------------------------

df["Flare_Class"] = df["Flare_Class"].fillna("NoFlare")

df["Active_Region"] = (
    df["Active_Region"]
    .fillna(-1)
    .astype(int)
)

df["Xray_Irradiance"] = (
    df["Xray_Irradiance"]
    .interpolate()
    .bfill()
    .ffill()
)

df["Background_Irradiance"] = (
    df["Background_Irradiance"]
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

print("\nSolar Flare Dataset Parsed Successfully!")

print(df.head())

print("\nShape:", df.shape)

print("\nSaved ->", OUTPUT_FILE)