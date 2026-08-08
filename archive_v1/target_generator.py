import pandas as pd


class TargetGenerator:

    def __init__(self):

        self.input_file = "data/processed/final_dataset.csv"

        self.output_file = "data/processed/training_dataset.csv"

    def load(self):

        print("Loading feature engineered dataset...")

        return pd.read_csv(
            self.input_file,
            parse_dates=["datetime"]
        )

    def create_targets(self, df):

        # Target variable
        target_column = "Bz_GSE"

        # OMNI data is hourly
        # 30 and 45 min cannot be represented exactly.
        # We use the next available hourly observation.

        df["target_30min"] = df[target_column].shift(-1)

        df["target_45min"] = df[target_column].shift(-1)

        df["target_6hr"] = df[target_column].shift(-6)

        df["target_12hr"] = df[target_column].shift(-12)

        return df

    def clean(self, df):

        df = df.dropna()

        return df

    def save(self, df):

        df.to_csv(
            self.output_file,
            index=False
        )

        print("\nTraining Dataset Saved!")

        print(df.shape)

    def run(self):

        df = self.load()

        df = self.create_targets(df)

        df = self.clean(df)

        self.save(df)


if __name__ == "__main__":

    TargetGenerator().run()