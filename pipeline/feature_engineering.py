import pandas as pd
import numpy as np
from pathlib import Path

INPUT = "data/merged/space_weather_master.csv"
OUTPUT = "data/processed/space_weather_features.csv"

print("Loading Master Dataset...")

df = pd.read_csv(
    INPUT,
    parse_dates=["datetime"]
)

# -------------------------------------------------
# Time Features
# -------------------------------------------------

print("Creating time features...")

df["Hour"] = df["datetime"].dt.hour
df["DayOfWeek"] = df["datetime"].dt.dayofweek
df["Month"] = df["datetime"].dt.month
df["DayOfYear"] = df["datetime"].dt.dayofyear

# -------------------------------------------------
# Important Features
# -------------------------------------------------

features = [

    "Solar_Wind_Speed",

    "Bz_GSM",

    "Dst",

    "Kp",

    "AE"

]

# -------------------------------------------------
# Lag Features
# -------------------------------------------------

print("Creating lag features...")

lags = [1,3,6,12,24]

for col in features:

    for lag in lags:

        df[f"{col}_lag_{lag}"] = df[col].shift(lag)

# -------------------------------------------------
# Rolling Mean
# -------------------------------------------------

print("Creating rolling means...")

windows = [3,6,12,24]

for col in features:

    for w in windows:

        df[f"{col}_mean_{w}"] = (

            df[col]

            .rolling(w)

            .mean()

        )

# -------------------------------------------------
# Rolling STD
# -------------------------------------------------

print("Creating rolling std...")

for col in features:

    for w in windows:

        df[f"{col}_std_{w}"] = (

            df[col]

            .rolling(w)

            .std()

        )

# -------------------------------------------------
# Multi-Horizon Targets
# -------------------------------------------------

print("Creating prediction targets...")

df["target_30min"] = df["Kp"].shift(-1)
df["target_45min"] = df["Kp"].shift(-2)
df["target_6hr"] = df["Kp"].shift(-6)
df["target_12hr"] = df["Kp"].shift(-12)

# -------------------------------------------------
# Remove Missing Rows
# -------------------------------------------------

print("Cleaning...")

df = df.dropna()

# -------------------------------------------------
# Save
# -------------------------------------------------

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT,
    index=False
)

print()

print("Feature Engineering Complete!")

print(df.shape)

print()

print("Saved ->", OUTPUT)