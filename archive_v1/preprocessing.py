import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler


class DataPreprocessor:

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.csv_path)
        print(f"Dataset Loaded Successfully: {self.df.shape}")
        return self.df

    def convert_datetime(self, column="datetime"):
        if column in self.df.columns:
            self.df[column] = pd.to_datetime(self.df[column])
            self.df = self.df.sort_values(column)

    def fill_missing_values(self):
        numeric_cols = self.df.select_dtypes(include=["number"]).columns

        imputer = SimpleImputer(strategy="median")

        self.df[numeric_cols] = imputer.fit_transform(
            self.df[numeric_cols]
        )

    def normalize_data(self):
        numeric_cols = self.df.select_dtypes(include=["number"]).columns

        scaler = MinMaxScaler()

        self.df[numeric_cols] = scaler.fit_transform(
            self.df[numeric_cols]
        )

    def save_processed(self, output_path):
        self.df.to_csv(output_path, index=False)
        print(f"Processed Dataset Saved: {output_path}")

    def run(self, output_path):
        self.load_data()
        self.convert_datetime()
        self.fill_missing_values()
        self.normalize_data()
        self.save_processed(output_path)