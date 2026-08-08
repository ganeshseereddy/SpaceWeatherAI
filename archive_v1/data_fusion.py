import pandas as pd


class DataFusion:

    def __init__(self):

        self.datasets = {}

    def load_dataset(self, name, path):

        df = pd.read_csv(path)

        df["datetime"] = pd.to_datetime(df["datetime"])

        self.datasets[name] = df

        print(f"{name}: {len(df)} rows loaded")

    def merge(self):

        keys = list(self.datasets.keys())

        if len(keys) == 0:
            raise ValueError("No datasets loaded.")

        merged = self.datasets[keys[0]]

        for key in keys[1:]:

            merged = pd.merge(
                merged,
                self.datasets[key],
                on="datetime",
                how="outer"
            )

        merged = merged.sort_values("datetime")

        merged = merged.ffill()

        merged = merged.bfill()

        return merged

    def save(self, df):

        output = "data/processed/fused_space_weather.csv"

        df.to_csv(output, index=False)

        print("Saved:", output)