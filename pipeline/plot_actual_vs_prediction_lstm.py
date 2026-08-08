import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from pipeline.dataset import SpaceWeatherDataset
from pipeline.models.lstm_model import MultiHorizonLSTM


# -------------------------------------------------
# Device
# -------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------
# Dataset
# -------------------------------------------------

dataset = SpaceWeatherDataset(
    "data/processed/space_weather_features_scaled.csv",
    sequence_length=24
)

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=False
)


# -------------------------------------------------
# Load Model
# -------------------------------------------------

model = MultiHorizonLSTM(
    input_size=126,
    hidden_size=128,
    num_layers=2,
    dropout=0.3
).to(device)

model.load_state_dict(
    torch.load(
        "models/best_lstm.pth",
        map_location=device
    )
)

model.eval()


# -------------------------------------------------
# Prediction
# -------------------------------------------------

predictions = []
targets = []

with torch.no_grad():

    for X, y in loader:

        X = X.to(device)

        output = model(X)

        predictions.append(output.cpu().numpy())
        targets.append(y.numpy())

predictions = np.concatenate(predictions)
targets = np.concatenate(targets)


# -------------------------------------------------
# Plot Settings
# -------------------------------------------------

os.makedirs("reports", exist_ok=True)

titles = [
    "30 Minutes Forecast",
    "45 Minutes Forecast",
    "6 Hours Forecast",
    "12 Hours Forecast"
]

filenames = [
    "actual_vs_prediction_30min.png",
    "actual_vs_prediction_45min.png",
    "actual_vs_prediction_6hr.png",
    "actual_vs_prediction_12hr.png"
]

# Number of recent samples to display
samples = 500


# -------------------------------------------------
# Generate Graphs
# -------------------------------------------------

for i in range(4):

    actual = targets[-samples:, i]
    pred = predictions[-samples:, i]

    plt.figure(figsize=(12,5))

    plt.plot(
        actual,
        label="Actual",
        linewidth=2,
        color="blue"
    )

    plt.plot(
        pred,
        label="Prediction",
        linewidth=2,
        color="orange"
    )

    plt.title(titles[i], fontsize=14)

    plt.xlabel("Recent Samples")
    plt.ylabel("Target Value")

    plt.grid(True, alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join("reports", filenames[i]),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("\nAll Actual vs Prediction graphs saved successfully.")