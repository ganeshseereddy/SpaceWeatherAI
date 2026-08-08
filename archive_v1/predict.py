import pandas as pd
import torch
import joblib

from archive_v1.model import LSTMModel
from archive_v1.sequence_generator import SequenceGenerator


class Predictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def predict(self, csv_path):

        # -----------------------------
        # Load Data
        # -----------------------------
        df = pd.read_csv(csv_path)

        # Keep only numeric columns
        df = df.select_dtypes(include=["number"])

        # -----------------------------
        # Load Saved Files
        # -----------------------------
        feature_columns = joblib.load(
            "models/feature_columns.pkl"
        )

        scaler = joblib.load(
            "models/scaler.pkl"
        )

        # -----------------------------
        # Keep Same Features
        # -----------------------------
        X = df[feature_columns]

        X_scaled = scaler.transform(X)

        # -----------------------------
        # Create Sequences
        # -----------------------------
        generator = SequenceGenerator(
            sequence_length=5
        )

        dummy_target = [0] * len(X_scaled)

        X_seq, _ = generator.create_sequences(
            X_scaled,
            dummy_target
        )

        X_seq = torch.tensor(
            X_seq,
            dtype=torch.float32
        )

        # -----------------------------
        # Load Model
        # -----------------------------
        model = LSTMModel(
            input_size=X_seq.shape[2]
        )

        model.load_state_dict(
            torch.load(
                "models/lstm_model.pth",
                map_location=self.device
            )
        )

        model.to(self.device)

        model.eval()

        # -----------------------------
        # Prediction
        # -----------------------------
        with torch.no_grad():

            predictions = model(
                X_seq.to(self.device)
            ).cpu().numpy().flatten()

        # First few rows have no prediction
        df = df.iloc[5:].copy()

        df["Predicted_30min"] = predictions

        return df