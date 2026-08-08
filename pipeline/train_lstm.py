import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torch.utils.data import random_split

from pipeline.dataset import SpaceWeatherDataset
from pipeline.models.lstm_model import MultiHorizonLSTM
from pipeline.trainer import Trainer


# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("Device :", device)

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))

print("=" * 60)


# ---------------------------------------
# Dataset
# ---------------------------------------

dataset = SpaceWeatherDataset(

    "data/processed/space_weather_features_scaled.csv",

    sequence_length=24

)

train_size = int(0.8 * len(dataset))

valid_size = len(dataset) - train_size

train_dataset, valid_dataset = random_split(

    dataset,

    [train_size, valid_size]

)


# ---------------------------------------
# DataLoader
# ---------------------------------------

train_loader = DataLoader(

    train_dataset,

    batch_size=256,

    shuffle=True,

    num_workers=0,

    pin_memory=True

)

valid_loader = DataLoader(

    valid_dataset,

    batch_size=256,

    shuffle=False,

    num_workers=0,

    pin_memory=True

)


# ---------------------------------------
# Model
# ---------------------------------------

model = MultiHorizonLSTM(

    input_size=126,

    hidden_size=128,

    num_layers=2,

    dropout=0.3

).to(device)


# ---------------------------------------
# Loss
# ---------------------------------------

criterion = nn.SmoothL1Loss()


# ---------------------------------------
# Optimizer
# ---------------------------------------

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=1e-4,

    weight_decay=1e-4

)


# ---------------------------------------
# Scheduler
# ---------------------------------------

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=3

)


# ---------------------------------------
# Trainer
# ---------------------------------------

trainer = Trainer(

    model=model,

    train_loader=train_loader,

    valid_loader=valid_loader,

    optimizer=optimizer,

    criterion=criterion,

    scheduler=scheduler,

    device=device,

    checkpoint_path="models/best_lstm.pth",

    epochs=50,

    patience=8,

    gradient_clip=1.0

)


# ---------------------------------------
# Start Training
# ---------------------------------------

history = trainer.fit()

import json
import os

os.makedirs("reports", exist_ok=True)

with open("reports/training_history.json", "w") as f:
    json.dump(history, f, indent=4)