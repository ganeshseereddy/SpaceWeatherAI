import pandas as pd

df = pd.read_csv("data/merged/space_weather_master.csv")

print(df[["datetime", "Kp", "Electron_Flux"]].head(20))

print("\n=========================")

print(df[["Kp", "Electron_Flux"]].describe())

print("\n=========================")

print("Kp Unique Values:", df["Kp"].nunique())

print("Electron_Flux Unique Values:", df["Electron_Flux"].nunique())
