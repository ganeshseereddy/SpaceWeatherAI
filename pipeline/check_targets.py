import pandas as pd

df = pd.read_csv("data/processed/space_weather_features_scaled.csv")

targets = [
    "target_30min",
    "target_45min",
    "target_6hr",
    "target_12hr"
]

print(df[targets].tail(20))

print("\nStatistics:\n")
print(df[targets].describe())