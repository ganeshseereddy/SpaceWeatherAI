import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset


class SpaceWeatherDataset(Dataset):

    def __init__(self,
                 csv_file,
                 sequence_length=24):

        print("Loading dataset...")

        self.df = pd.read_csv(csv_file)

        self.sequence_length = sequence_length

        self.targets = [
            "target_30min",
            "target_45min",
            "target_6hr",
            "target_12hr"
        ]

        # Remove datetime
        if "datetime" in self.df.columns:
            self.df = self.df.drop(columns=["datetime"])

        self.feature_columns = [

            c for c in self.df.columns

            if c not in self.targets

        ]

        self.features = self.df[
            self.feature_columns
        ].values.astype(np.float32)

        self.labels = self.df[
            self.targets
        ].values.astype(np.float32)

        print()

        print("Dataset Loaded")

        print("Features :", self.features.shape)

        print("Targets  :", self.labels.shape)

    def __len__(self):

        return len(self.features) - self.sequence_length

    def __getitem__(self, idx):

        X = self.features[
            idx:idx+self.sequence_length
        ]

        y = self.labels[
            idx+self.sequence_length
        ]

        return (
            torch.from_numpy(X),
            torch.from_numpy(y)
        )