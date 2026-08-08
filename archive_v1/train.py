import pandas as pd
import numpy as np
import torch
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

from archive_v1.model import LSTMModel
from archive_v1.sequence_generator import SequenceGenerator


# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("data/processed/feature_engineered_data.csv")

df = df.select_dtypes(include=["number"])

target = "target_30min"

drop_columns = [
    "target_30min",
    "target_45min",
    "target_6hr",
    "target_12hr"
]

X = df.drop(columns=[c for c in drop_columns if c in df.columns])

y = df[target]

# Save feature names
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

# -----------------------------
# Normalize
# -----------------------------
scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")

# -----------------------------
# Sequence Creation
# -----------------------------
sequence_length = 5

generator = SequenceGenerator(sequence_length)

X_seq, y_seq = generator.create_sequences(
    X_scaled,
    y.values
)

# -----------------------------
# Convert to Tensor
# -----------------------------
X_seq = torch.tensor(
    X_seq,
    dtype=torch.float32
)

y_seq = torch.tensor(
    y_seq,
    dtype=torch.float32
).view(-1,1)

# -----------------------------
# Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_seq,
    y_seq,
    test_size=0.2,
    random_state=42
)

train_loader = DataLoader(
    TensorDataset(X_train,y_train),
    batch_size=8,
    shuffle=True
)

# -----------------------------
# Model
# -----------------------------
model = LSTMModel(
    input_size=X_train.shape[2]
)

criterion = torch.nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 50

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for batch_x,batch_y in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_x)

        loss = criterion(outputs,batch_y)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch {epoch+1}/{epochs} Loss: {running_loss:.6f}"
    )

torch.save(
    model.state_dict(),
    "models/lstm_model.pth"
)

print("\nTraining Completed Successfully!")