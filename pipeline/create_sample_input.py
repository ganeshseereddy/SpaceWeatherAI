import pandas as pd
from pathlib import Path

# ----------------------------------------
# Load Dataset
# ----------------------------------------

INPUT = "data/processed/space_weather_features_scaled.csv"

print("Loading dataset...")

df = pd.read_csv(INPUT)

# ----------------------------------------
# Remove Target Columns
# ----------------------------------------

sample = df.drop(
    columns=[
        "target_30min",
        "target_45min",
        "target_6hr",
        "target_12hr"
    ],
    errors="ignore"
)

# ----------------------------------------
# Take Last 24 Rows
# ----------------------------------------

sample = sample.tail(24)

# ----------------------------------------
# Save
# ----------------------------------------

Path("data/sample").mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT = "data/sample/sample_input.csv"

sample.to_csv(
    OUTPUT,
    index=False
)

print()

print("Sample Created Successfully!")

print()

print(sample.shape)

print()

print("Saved ->", OUTPUT)