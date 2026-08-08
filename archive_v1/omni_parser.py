import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class OmniParser:

    def __init__(self):

        self.input_file = "data/raw/omni2_all_years.dat"

        self.output_file = "data/processed/omni_selected.csv"

        # Official OMNI word positions (0-based indices)
        self.columns = {
            "Year": 0,
            "Day": 1,
            "Hour": 2,
            "Field_Magnitude": 8,
            "Bx_GSE": 12,
            "By_GSE": 13,
            "Bz_GSE": 14,
            "Proton_Temperature": 22,
            "Proton_Density": 23,
            "Plasma_Speed": 24,
            "Flow_Pressure": 28,
            "Electric_Field": 35,
            "Plasma_Beta": 36,
            "Alfven_Mach": 37,
            "Kp_Index": 38,
            "Sunspot_Number": 39,
            "Dst_Index": 40,
            "AE_Index": 41,
            "ap_Index": 49,
            "F107_Index": 50
        }

    def run(self):

        print("Loading OMNI Dataset...")

        df = pd.read_csv(
            self.input_file,
            sep=r"\s+",
            engine="python",
            header=None
        )

        selected = pd.DataFrame()

        for name, idx in self.columns.items():
            selected[name] = df.iloc[:, idx]

        dt = []

        for y, d, h in zip(
            selected["Year"],
            selected["Day"],
            selected["Hour"]
        ):
            dt.append(
                datetime(int(y), 1, 1)
                + timedelta(days=int(d)-1, hours=int(h))
            )

        selected.insert(0, "datetime", dt)

        selected.replace(
            [
                99999,
                9999,
                999.9,
                99999.9,
                9999999,
                999999,
                99.99
            ],
            np.nan,
            inplace=True
        )

        selected.ffill(inplace=True)
        selected.bfill(inplace=True)

        selected.to_csv(
            self.output_file,
            index=False
        )

        print(selected.head())

        print("\nSaved:", self.output_file)


if __name__ == "__main__":

    OmniParser().run()