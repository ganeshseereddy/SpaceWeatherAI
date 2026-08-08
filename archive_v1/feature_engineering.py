import pandas as pd


class FeatureEngineer:

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.csv_path)

        self.df["datetime"] = pd.to_datetime(self.df["datetime"])

        self.df = self.df.sort_values("datetime")

        return self.df

    def create_time_features(self):

        self.df["year"] = self.df["datetime"].dt.year
        self.df["month"] = self.df["datetime"].dt.month
        self.df["day"] = self.df["datetime"].dt.day
        self.df["hour"] = self.df["datetime"].dt.hour
        self.df["minute"] = self.df["datetime"].dt.minute
        self.df["dayofweek"] = self.df["datetime"].dt.dayofweek

    def create_lag_features(self):

        self.df["electron_flux_lag1"] = self.df["electron_flux"].shift(1)
        self.df["electron_flux_lag2"] = self.df["electron_flux"].shift(2)
        self.df["electron_flux_lag3"] = self.df["electron_flux"].shift(3)

    def create_rolling_features(self):

        self.df["rolling_mean_3"] = self.df["electron_flux"].rolling(3).mean()
        self.df["rolling_std_3"] = self.df["electron_flux"].rolling(3).std()

    def create_difference_features(self):

        self.df["flux_difference"] = self.df["electron_flux"].diff()

    def create_prediction_targets(self):

        self.df["target_30min"] = self.df["electron_flux"].shift(-1)
        self.df["target_45min"] = self.df["electron_flux"].shift(-2)
        self.df["target_6hr"] = self.df["electron_flux"].shift(-6)
        self.df["target_12hr"] = self.df["electron_flux"].shift(-12)

    def clean_data(self):

        self.df = self.df.bfill()
        self.df = self.df.ffill()

    def save(self):

        self.df.to_csv(
            "data/processed/feature_engineered_data.csv",
            index=False
        )

    def run(self):

        self.load_data()

        self.create_time_features()

        self.create_lag_features()

        self.create_rolling_features()

        self.create_difference_features()

        self.create_prediction_targets()

        self.clean_data()

        self.save()

        print("Feature Engineering Completed Successfully!")