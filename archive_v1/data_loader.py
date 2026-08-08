import pandas as pd


class SpaceWeatherDataLoader:

    def __init__(self, path):

        self.path = path

    def load(self):

        df = pd.read_csv(self.path)

        print("Rows :", len(df))
        print("Columns :", len(df.columns))

        return df