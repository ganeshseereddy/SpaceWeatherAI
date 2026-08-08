import torch
import numpy as np

from pipeline.models.lstm_model import MultiHorizonLSTM

# ---------------------------------------
# Device
# ---------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ---------------------------------------
# Load Model
# ---------------------------------------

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

# ---------------------------------------
# Prediction Function
# ---------------------------------------

def predict(input_sequence):

    input_sequence = np.array(
        input_sequence,
        dtype=np.float32
    )

    input_sequence = torch.tensor(
        input_sequence,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        prediction = model(input_sequence)

    return prediction.cpu().numpy()[0]