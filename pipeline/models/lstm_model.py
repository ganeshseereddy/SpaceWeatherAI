import torch
import torch.nn as nn


class MultiHorizonLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=1,
        dropout=0.3
    ):
        super().__init__()

        # LSTM
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,      # dropout is ignored when num_layers=1
            bidirectional=False
        )

        # Dropout after LSTM
        self.dropout = nn.Dropout(dropout)

        # Regression Head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 4)
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Xavier initialization for Linear layers.
        Orthogonal initialization for LSTM hidden weights.
        """

        for name, param in self.named_parameters():

            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

            elif "weight_hh" in name:
                nn.init.orthogonal_(param)

            elif "bias" in name:
                nn.init.constant_(param, 0)

    def forward(self, x):

        # Safety check
        if torch.isnan(x).any():
            raise ValueError("NaN detected in model input")

        # LSTM
        out, (hidden, cell) = self.lstm(x)

        if torch.isnan(out).any():
            raise ValueError("NaN detected after LSTM")

        # Last timestep
        out = out[:, -1, :]

        # Dropout
        out = self.dropout(out)

        # Fully Connected
        out = self.fc(out)

        if torch.isnan(out).any():
            raise ValueError("NaN detected after Fully Connected layer")

        return out