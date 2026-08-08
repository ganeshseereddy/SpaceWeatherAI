import os
import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from sklearn.preprocessing import MinMaxScaler

from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split


##############################################
# Configuration
##############################################

DATASET_PATH = "data/processed/training_dataset.csv"

MODEL_PATH = "models/final_forecast_model.pth"

SCALER_PATH = "models/scaler_v3.pkl"

FEATURE_PATH = "models/features_v3.pkl"

SEQUENCE_LENGTH = 24

BATCH_SIZE = 64

EPOCHS = 50

LEARNING_RATE = 0.001


##############################################
# Load Dataset
##############################################

print("Loading Dataset...")

df = pd.read_csv(DATASET_PATH)

target_columns = [

    "target_30min",

    "target_45min",

    "target_6hr",

    "target_12hr"

]

feature_columns = [

    c for c in df.columns

    if c not in target_columns

    and c != "datetime"

]

X = df[feature_columns]

y = df[target_columns]

print("Samples :", len(df))

print("Features :", len(feature_columns))

##############################################
# Scaling
##############################################

print("Scaling Features...")

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

joblib.dump(

    scaler,

    SCALER_PATH

)

joblib.dump(

    feature_columns,

    FEATURE_PATH

)

##############################################
# Dataset
##############################################

class SpaceWeatherDataset(Dataset):

    def __init__(

        self,

        X,

        y,

        sequence_length

    ):

        self.X = X

        self.y = y

        self.sequence_length = sequence_length

    def __len__(self):

        return len(self.X) - self.sequence_length

    def __getitem__(self, index):

        sequence = self.X[

            index:

            index + self.sequence_length

        ]

        target = self.y[

            index + self.sequence_length

        ]

        return (

            torch.tensor(

                sequence,

                dtype=torch.float32

            ),

            torch.tensor(

                target,

                dtype=torch.float32

            )

        )

##############################################
# Create Dataset
##############################################

dataset = SpaceWeatherDataset(

    X_scaled,

    y.values,

    SEQUENCE_LENGTH

)

print("Sequences :", len(dataset))

##############################################
# Split
##############################################

train_size = int(

    0.8 * len(dataset)

)

valid_size = len(dataset) - train_size

train_dataset, valid_dataset = random_split(

    dataset,

    [

        train_size,

        valid_size

    ]

)

##############################################
# DataLoader
##############################################

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=0,

    pin_memory=True

)

valid_loader = DataLoader(

    valid_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=True

)

print("Train batches :", len(train_loader))

print("Validation batches :", len(valid_loader))

##############################################
# Model
##############################################

class ForecastLSTM(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Sequential(

            nn.Linear(128,64),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(64,32),

            nn.ReLU(),

            nn.Linear(32,4)

        )

    def forward(self,x):

        output,(hidden,cell)=self.lstm(x)

        output=hidden[-1]

        output=self.dropout(output)

        output=self.fc(output)

        return output


##############################################
# GPU Configuration
##############################################

device=torch.device(

    "cuda"

    if torch.cuda.is_available()

    else "cpu"

)

print("\nUsing Device :",device)

if torch.cuda.is_available():

    print(

        "GPU :",torch.cuda.get_device_name(0)

    )


##############################################
# Create Model
##############################################

model=ForecastLSTM(

    input_size=len(feature_columns)

)

model=model.to(device)


##############################################
# Loss
##############################################

criterion=nn.MSELoss()


##############################################
# Optimizer
##############################################

optimizer=torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-5

)


##############################################
# Scheduler
##############################################

scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="min",

    factor=0.5,

    patience=3

)


##############################################
# Mixed Precision
##############################################

scaler=torch.amp.GradScaler(

    "cuda",

    enabled=torch.cuda.is_available()

)


##############################################
# Early Stopping
##############################################

best_loss=float("inf")

patience=8

counter=0


print("\nModel Ready!")

print(model)


##############################################
# Training Loop
##############################################

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    ##########################################
    # Train
    ##########################################

    model.train()

    train_loss = 0.0

    for batch_x, batch_y in train_loader:

        batch_x = batch_x.to(device, non_blocking=True)

        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast(
            device_type="cuda",
            enabled=torch.cuda.is_available()
        ):

            outputs = model(batch_x)

            loss = criterion(outputs, batch_y)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    ##########################################
    # Validation
    ##########################################

    model.eval()

    valid_loss = 0.0

    with torch.no_grad():

        for batch_x, batch_y in valid_loader:

            batch_x = batch_x.to(device, non_blocking=True)

            batch_y = batch_y.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=torch.cuda.is_available()
            ):

                outputs = model(batch_x)

                loss = criterion(outputs, batch_y)

            valid_loss += loss.item()

    valid_loss /= len(valid_loader)

    ##########################################
    # Scheduler
    ##########################################

    scheduler.step(valid_loss)

    ##########################################
    # Print Progress
    ##########################################

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.6f} | "
        f"Valid Loss: {valid_loss:.6f} | "
        f"LR: {current_lr:.6f}"
    )

    ##########################################
    # Save Best Model
    ##########################################

    if valid_loss < best_loss:

        best_loss = valid_loss

        counter = 0

        os.makedirs("models", exist_ok=True)

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("✅ Best model saved!")

    else:

        counter += 1

        print(f"No improvement ({counter}/{patience})")

    ##########################################
    # Early Stopping
    ##########################################

    if counter >= patience:

        print("\n🛑 Early stopping triggered.")

        break