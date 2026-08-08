import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from pipeline.dataset import SpaceWeatherDataset
from pipeline.models.lstm_model import MultiHorizonLSTM


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = SpaceWeatherDataset(
    "data/processed/space_weather_features_scaled.csv",
    sequence_length=24
)

loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=False
)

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

errors = (targets - predictions).flatten()

os.makedirs("reports", exist_ok=True)

plt.figure(figsize=(8,5))

plt.hist(
    errors,
    bins=50
)

plt.title("Error Distribution")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reports/error_distribution.png",
    dpi=300
)

plt.close()

print("Error distribution saved successfully.")