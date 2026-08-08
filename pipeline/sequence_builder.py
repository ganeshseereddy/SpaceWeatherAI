import pandas as pd
import numpy as np
from pathlib import Path

INPUT = "data/processed/space_weather_features_scaled.csv"

print("Loading Feature Dataset...")

df = pd.read_csv(INPUT)

# ----------------------------------
# Remove datetime
# ----------------------------------

df = df.drop(columns=["datetime"])

# ----------------------------------
# Targets
# ----------------------------------

targets = [

    "target_30min",
    "target_45min",
    "target_6hr",
    "target_12hr"

]

# ----------------------------------
# Features
# ----------------------------------

feature_columns = [

    c

    for c in df.columns

    if c not in targets

]

# ----------------------------------
# Sequence Length
# ----------------------------------

SEQ_LEN = 24

print("Building sequences...")

X = []

y30 = []

y45 = []

y6 = []

y12 = []

for i in range(

    len(df)-SEQ_LEN

):

    X.append(

        df[feature_columns]

        .iloc[i:i+SEQ_LEN]

        .values

    )

    y30.append(

        df["target_30min"]

        .iloc[i+SEQ_LEN]

    )

    y45.append(

        df["target_45min"]

        .iloc[i+SEQ_LEN]

    )

    y6.append(

        df["target_6hr"]

        .iloc[i+SEQ_LEN]

    )

    y12.append(

        df["target_12hr"]

        .iloc[i+SEQ_LEN]

    )

X = np.array(X)

y30 = np.array(y30)

y45 = np.array(y45)

y6 = np.array(y6)

y12 = np.array(y12)

Path("data/processed").mkdir(

    exist_ok=True

)

np.save(

    "data/processed/X.npy",

    X

)

np.save(

    "data/processed/y30.npy",

    y30

)

np.save(

    "data/processed/y45.npy",

    y45

)

np.save(

    "data/processed/y6.npy",

    y6

)

np.save(

    "data/processed/y12.npy",

    y12

)

print()

print("Sequence Dataset Created!")

print()

print("X Shape:",X.shape)

print("30 min:",y30.shape)

print("45 min:",y45.shape)

print("6 hr:",y6.shape)

print("12 hr:",y12.shape)