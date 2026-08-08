import pandas as pd

df = pd.read_csv("data/processed/space_weather_features.csv")

print(df["Electron_Flux"].describe())

print("\nUnique Values:", df["Electron_Flux"].nunique())

print("\nTop 20 Most Frequent Values:\n")
print(df["Electron_Flux"].value_counts().head(20))