import pandas as pd

df = pd.read_csv("data/processed/space_weather_features.csv")

numeric = df.select_dtypes(include="number")

skew = numeric.skew().sort_values(ascending=False)

print("\nTop 30 Most Skewed Features\n")

print(skew.head(30))