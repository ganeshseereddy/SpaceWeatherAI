import pandas as pd

df = pd.read_csv("data/processed/space_weather_features.csv")

print(df["Kp"].describe())

print("\nUnique Values:", df["Kp"].nunique())

print("\nTop 20 Most Frequent Values:")
print(df["Kp"].value_counts().head(20))