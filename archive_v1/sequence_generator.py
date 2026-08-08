import numpy as np


class SequenceGenerator:

    def __init__(self, sequence_length=24):
        self.sequence_length = sequence_length

    def create_sequences(self, X, y):

        X_sequences = []
        y_sequences = []

        for i in range(len(X) - self.sequence_length):

            X_sequences.append(
                X[i:i + self.sequence_length]
            )

            y_sequences.append(
                y[i + self.sequence_length]
            )

        return (
            np.array(X_sequences),
            np.array(y_sequences)
        )