import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------------
# Paths
# -------------------------------

RAW_FILE = Path("data/raw/omni2_all_years.dat")
OUTPUT_FILE = Path("data/processed/omni_processed.csv")

# -------------------------------
# Official NASA OMNI2 Columns
# -------------------------------

columns = [

    "Year",
    "Day",
    "Hour",
    "Bartels_Rotation",
    "IMF_ID",
    "SW_ID",
    "IMF_Points",
    "Plasma_Points",

    "B_Magnitude",
    "B_Vector",
    "Lat_Angle",
    "Long_Angle",

    "Bx_GSE",
    "By_GSE",
    "Bz_GSE",

    "By_GSM",
    "Bz_GSM",

    "Sigma_B",
    "Sigma_Vector",
    "Sigma_Bx",
    "Sigma_By",
    "Sigma_Bz",

    "Proton_Temperature",
    "Proton_Density",

    "Solar_Wind_Speed",

    "Flow_Longitude",
    "Flow_Latitude",

    "Alpha_Proton_Ratio",

    "Flow_Pressure",

    "Sigma_T",
    "Sigma_N",
    "Sigma_V",
    "Sigma_Phi",
    "Sigma_Theta",
    "Sigma_Alpha",

    "Electric_Field",

    "Plasma_Beta",

    "Alfven_Mach",

    "Kp",

    "Sunspot_Number",

    "Dst",

    "AE",

    "Proton_Flux_1MeV",
    "Proton_Flux_2MeV",
    "Proton_Flux_4MeV",
    "Proton_Flux_10MeV",
    "Proton_Flux_30MeV",
    "Proton_Flux_60MeV",

    "Flux_Flag",

    "ap",

    "F10_7",

    "PCN",

    "AL",

    "AU",

    "Magnetosonic_Mach"

]

print("Loading OMNI dataset...")

df = pd.read_csv(

    RAW_FILE,

    sep=r"\s+",

    header=None,

    names=columns,

    engine="python"

)

print(df.head())

# -------------------------------
# Create datetime
# -------------------------------

df["datetime"] = (

    pd.to_datetime(

        df["Year"],

        format="%Y"

    )

    +

    pd.to_timedelta(

        df["Day"] - 1,

        unit="D"

    )

    +

    pd.to_timedelta(

        df["Hour"],

        unit="h"

    )

)

# -------------------------------
# Replace NASA Fill Values
# -------------------------------

fill_values = [

    9999999,
    999999.99,
    99999.99,
    99999,
    9999,
    9999.9,
    999.9,
    999,
    99.99,
    99.9,
    99,
    9.999

]

df.replace(fill_values, np.nan, inplace=True)

# -------------------------------
# Move datetime to first column
# -------------------------------

cols = ["datetime"] + [

    c

    for c in df.columns

    if c != "datetime"

]

df = df[cols]

# -------------------------------
# Save
# -------------------------------

OUTPUT_FILE.parent.mkdir(

    parents=True,

    exist_ok=True

)

df.to_csv(

    OUTPUT_FILE,

    index=False

)

print("\nDone!")

print(df.shape)

print(f"\nSaved -> {OUTPUT_FILE}")