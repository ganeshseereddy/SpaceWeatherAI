import pandas as pd
from pathlib import Path
from sklearn.preprocessing import RobustScaler
import joblib

INPUT = "data/processed/space_weather_features.csv"
OUTPUT = "data/processed/space_weather_features_scaled.csv"

print("Loading feature dataset...")

df = pd.read_csv(INPUT)

# -----------------------------
# Target columns
# -----------------------------

target_cols = [
    "target_30min",
    "target_45min",
    "target_6hr",
    "target_12hr"
]

# -----------------------------
# Keep datetime
# -----------------------------

datetime_col = df["datetime"]

# -----------------------------
# Feature columns
# -----------------------------

feature_cols = [
    c for c in df.columns
    if c not in target_cols + ["datetime"]
]

print(f"Scaling {len(feature_cols)} feature columns...")

# -----------------------------
# Standard Scaling
# -----------------------------

from sklearn.preprocessing import RobustScaler

scaler = RobustScaler(
    quantile_range=(5, 95)
)

df[feature_cols] = scaler.fit_transform(df[feature_cols])

# -----------------------------
# Restore datetime
# -----------------------------

df["datetime"] = datetime_col

# -----------------------------
# Save scaler
# -----------------------------

Path("models").mkdir(exist_ok=True)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

# -----------------------------
# Save scaled dataset
# -----------------------------

df.to_csv(
    OUTPUT,
    index=False
)

print("\nScaling Complete!")

print(df.shape)

print("\nScaler saved -> models/scaler.pkl")

print("\nDataset saved ->", OUTPUT)