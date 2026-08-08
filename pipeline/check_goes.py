import pandas as pd

df = pd.read_csv("data/processed/goes_processed.csv")

print(df.head())

print("\nShape:", df.shape)

print("\nElectron Flux Statistics:\n")
print(df["Electron_Flux"].describe())

print("\nUnique Values:", df["Electron_Flux"].nunique())

print("\nTop 20 Values:\n")
print(df["Electron_Flux"].value_counts().head(20))