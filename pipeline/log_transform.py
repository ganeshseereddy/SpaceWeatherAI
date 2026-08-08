import numpy as np
import pandas as pd

INPUT = "data/processed/space_weather_features.csv"
OUTPUT = "data/processed/space_weather_features_log.csv"

print("Loading dataset...")

df = pd.read_csv(INPUT)

log_columns = [
    "Sigma_T",
    "Electron_Flux_mean_6",
    "Electron_Flux_mean_12",
    "Electron_Flux_mean_24",
    "Proton_Temperature",
    "Sigma_N",
    "Sigma_B"
]

for col in log_columns:

    if col in df.columns:

        print(f"Transforming {col}")

        # Make values non-negative before log1p
        minimum = df[col].min()

        if minimum < 0:
            df[col] = df[col] - minimum

        df[col] = np.log1p(df[col])

df.to_csv(
    OUTPUT,
    index=False
)

print("\nSaved ->", OUTPUT)