import numpy as np

from archive_v1.sequence_generator import SequenceGenerator

X = np.random.rand(100, 5)
y = np.random.rand(100)

generator = SequenceGenerator(sequence_length=24)

X_seq, y_seq = generator.create_sequences(X, y)

print("Input Shape :", X_seq.shape)
print("Target Shape:", y_seq.shape)