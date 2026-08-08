import pandas as pd
import numpy as np


class FeatureExtractor:

    def __init__(self):

        self.input_file = "data/processed/omni_clean.csv"

        self.output_file = "data/processed/omni_features.csv"

    def load(self):

        print("Loading dataset...")

        df = pd.read_csv(
            self.input_file,
            parse_dates=["datetime"]
        )

        return df

    def add_time_features(self, df):

        df["hour"] = df["datetime"].dt.hour
        df["day"] = df["datetime"].dt.day
        df["month"] = df["datetime"].dt.month

        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
        df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

        return df

    def engineer(self, df):

        numeric = df.select_dtypes(include=["number"]).columns[:10]

        for col in numeric:

            print(f"Processing {col}")

            df[f"{col}_lag1"] = df[col].shift(1)

            df[f"{col}_lag6"] = df[col].shift(6)

            df[f"{col}_lag24"] = df[col].shift(24)

            df[f"{col}_mean24"] = df[col].rolling(24).mean()

        return df

    def clean(self, df):

        df = df.ffill()

        df = df.bfill()

        return df.copy()

    def save(self, df):

        df.to_csv(
            self.output_file,
            index=False
        )

        print("Saved Successfully!")

    def run(self):

        df = self.load()

        df = self.add_time_features(df)

        df = self.engineer(df)

        df = self.clean(df)

        self.save(df)


if __name__ == "__main__":

    FeatureExtractor().run()