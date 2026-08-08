import pandas as pd
import numpy as np


class FeatureEngineering:

    def __init__(self):

        self.input_file = "data/processed/omni_selected.csv"

        self.output_file = "data/processed/final_dataset.csv"

    def load(self):

        df = pd.read_csv(
            self.input_file,
            parse_dates=["datetime"]
        )

        return df

    def add_time_features(self, df):

        df["hour"] = df["datetime"].dt.hour
        df["dayofyear"] = df["datetime"].dt.dayofyear
        df["month"] = df["datetime"].dt.month

        df["hour_sin"] = np.sin(
            2*np.pi*df["hour"]/24
        )

        df["hour_cos"] = np.cos(
            2*np.pi*df["hour"]/24
        )

        return df

    def add_lag_features(self, df):

        important = [

            "Bz_GSE",

            "Plasma_Speed",

            "Proton_Density",

            "Kp_Index",

            "Dst_Index",

            "F107_Index"

        ]

        for col in important:

            print(f"Creating lag features for {col}")

            df[f"{col}_lag1"] = df[col].shift(1)

            df[f"{col}_lag3"] = df[col].shift(3)

            df[f"{col}_lag6"] = df[col].shift(6)

            df[f"{col}_lag12"] = df[col].shift(12)

            df[f"{col}_lag24"] = df[col].shift(24)

        return df

    def add_rolling_features(self, df):

        important = [

            "Bz_GSE",

            "Plasma_Speed",

            "Proton_Density"

        ]

        for col in important:

            print(f"Rolling stats for {col}")

            df[f"{col}_mean24"] = (

                df[col]

                .rolling(24)

                .mean()

            )

            df[f"{col}_std24"] = (

                df[col]

                .rolling(24)

                .std()

            )

        return df

    def clean(self, df):

        df = df.ffill()

        df = df.bfill()

        return df

    def save(self, df):

        df.to_csv(

            self.output_file,

            index=False

        )

        print("\nDataset Saved Successfully!")

        print(df.shape)

    def run(self):

        df = self.load()

        df = self.add_time_features(df)

        df = self.add_lag_features(df)

        df = self.add_rolling_features(df)

        df = self.clean(df)

        self.save(df)


if __name__ == "__main__":

    FeatureEngineering().run()