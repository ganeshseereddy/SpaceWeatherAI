import pandas as pd
import torch

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from archive_v1.model import LSTMModel


class Evaluator:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def evaluate(self):

        df = pd.read_csv(
            "data/processed/feature_engineered_data.csv"
        )

        # Keep only numeric columns
        df = df.select_dtypes(include=["number"])

        target = "target_30min"

        drop_columns = [
            "target_30min",
            "target_45min",
            "target_6hr",
            "target_12hr"
        ]

        X = df.drop(
            columns=[c for c in drop_columns if c in df.columns]
        )

        y = df[target]

        X = torch.tensor(
            X.values,
            dtype=torch.float32
        ).unsqueeze(1)

        model = LSTMModel(
            input_size=X.shape[2]
        )

        model.load_state_dict(
            torch.load(
                "models/lstm_model.pth",
                map_location=self.device
            )
        )

        model.to(self.device)
        model.eval()

        with torch.no_grad():
            predictions = model(
                X.to(self.device)
            ).cpu().numpy().flatten()

        mae = mean_absolute_error(y, predictions)
        mse = mean_squared_error(y, predictions)
        rmse = mse ** 0.5
        r2 = r2_score(y, predictions)

        print("\n========== MODEL EVALUATION ==========")
        print(f"MAE  : {mae:.4f}")
        print(f"MSE  : {mse:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"R²   : {r2:.4f}")
        print("======================================")