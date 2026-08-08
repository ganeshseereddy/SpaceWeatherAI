import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score
)

from torch.utils.data import DataLoader

from pipeline.dataset import SpaceWeatherDataset
from pipeline.models.lstm_model import MultiHorizonLSTM


# -------------------------------------------------
# Device
# -------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("Device :", device)
print("=" * 60)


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
# Model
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

print("Best LSTM Loaded")


# -------------------------------------------------
# Prediction
# -------------------------------------------------

predictions = []
targets = []

with torch.no_grad():

    for X, y in loader:

        X = X.to(device)

        output = model(X)

        predictions.append(
            output.cpu().numpy()
        )

        targets.append(
            y.numpy()
        )


predictions = np.concatenate(predictions)
targets = np.concatenate(targets)


# -------------------------------------------------
# Metrics
# -------------------------------------------------

mae = mean_absolute_error(
    targets,
    predictions
)

mse = mean_squared_error(
    targets,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    targets,
    predictions
)

mape = np.mean(
    np.abs(
        (targets - predictions) /
        (targets + 1e-8)
    )
) * 100

evs = explained_variance_score(
    targets,
    predictions
)


metrics = {

    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2 Score": float(r2),
    "MAPE": float(mape),
    "Explained Variance": float(evs)

}


# -------------------------------------------------
# Print
# -------------------------------------------------

print("\nEvaluation Metrics\n")

for k, v in metrics.items():

    print(f"{k:25}: {v:.6f}")


# -------------------------------------------------
# Save Metrics
# -------------------------------------------------

os.makedirs(
    "reports",
    exist_ok=True
)

with open(
    "reports/lstm_metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# -------------------------------------------------
# Save Predictions
# -------------------------------------------------

columns = [
    "Pred_30min",
    "Pred_45min",
    "Pred_6hr",
    "Pred_12hr"
]

pred_df = pd.DataFrame(
    predictions,
    columns=columns
)

pred_df.to_csv(
    "reports/lstm_predictions.csv",
    index=False
)


# -------------------------------------------------
# Actual vs Prediction Plot
# -------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(
    targets[:,0],
    label="Actual"
)

plt.plot(
    predictions[:,0],
    label="Prediction"
)

plt.title("30 Minute Forecast")

plt.legend()

plt.tight_layout()

plt.savefig(
    "reports/actual_vs_prediction.png"
)

plt.close()


print("\nEvaluation Completed Successfully.")