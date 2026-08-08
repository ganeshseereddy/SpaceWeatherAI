import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from pipeline.dataset import SpaceWeatherDataset
from pipeline.models.lstm_model import MultiHorizonLSTM


# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset
dataset = SpaceWeatherDataset(
    "data/processed/space_weather_features_scaled.csv",
    sequence_length=24
)

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=False
)


# Model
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

# Residuals
residuals = targets - predictions

os.makedirs("reports", exist_ok=True)

titles = [
    "30 Minutes",
    "45 Minutes",
    "6 Hours",
    "12 Hours"
]

files = [
    "residual_30min.png",
    "residual_45min.png",
    "residual_6hr.png",
    "residual_12hr.png"
]

for i in range(4):

    plt.figure(figsize=(8,5))

    plt.scatter(
        predictions[:, i],
        residuals[:, i],
        s=5,
        alpha=0.5
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Residual")

    plt.title(f"Residual Plot ({titles[i]})")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join("reports", files[i]),
        dpi=300
    )

    plt.close()

print("Residual plots saved successfully.")