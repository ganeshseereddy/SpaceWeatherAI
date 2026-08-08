import matplotlib.pyplot as plt
import json
import os

# Load history
with open("reports/training_history.json", "r") as f:
    history = json.load(f)

plt.figure(figsize=(8,5))

plt.plot(
    history["train_loss"],
    label="Train Loss",
    linewidth=2
)

plt.plot(
    history["valid_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.grid(True)
plt.legend()

os.makedirs("reports", exist_ok=True)

plt.savefig(
    "reports/loss_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Loss curve saved.")