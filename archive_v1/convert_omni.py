import pandas as pd

column_names = [
    "Year",
    "Day",
    "Hour",
    "Bartels_Rotation",
    "IMF_ID",
    "SW_ID",
    "Points_IMF",
    "Points_Plasma",
    "Percent_Interp",
    "Time_Shift",
    "RMS_Time",
    "RMS_Phase",
    "Delta_Time",
    "Field_Magnitude"
]

df = pd.read_csv(
    "data/raw/omni2_all_years.dat",
    sep=r"\s+",
    engine="python",
    header=None,
    usecols=range(len(column_names))
)

df.columns = column_names

print(df.head())

df.to_csv(
    "data/processed/omni_preview.csv",
    index=False
)

print("✅ Preview CSV created successfully!")