import os
import time
import torch

from tqdm import tqdm


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        valid_loader,
        optimizer,
        criterion,
        scheduler,
        device,
        checkpoint_path="models/best_lstm.pth",
        epochs=50,
        patience=8,
        gradient_clip=1.0
    ):

        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader

        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler

        self.device = device

        self.epochs = epochs
        self.patience = patience
        self.gradient_clip = gradient_clip

        self.checkpoint_path = checkpoint_path

        self.best_loss = float("inf")
        self.counter = 0

        self.history = {
            "train_loss": [],
            "valid_loss": []
        }

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=torch.cuda.is_available()
        )

        os.makedirs(
            os.path.dirname(self.checkpoint_path),
            exist_ok=True
        )

    # ---------------------------------------------------

    def save_checkpoint(self):

        torch.save(
            self.model.state_dict(),
            self.checkpoint_path
        )

    # ---------------------------------------------------

    def load_checkpoint(self):

        if os.path.exists(self.checkpoint_path):

            self.model.load_state_dict(

                torch.load(
                    self.checkpoint_path,
                    map_location=self.device
                )

            )

            print("\nCheckpoint Loaded\n")
        # ---------------------------------------------------

    def train_one_epoch(self):

        self.model.train()

        running_loss = 0.0

        progress = tqdm(
            self.train_loader,
            desc="Training",
            leave=False
        )

        for batch_idx, (X_batch, y_batch) in enumerate(progress):

            X_batch = X_batch.to(
                self.device,
                non_blocking=True
            )

            y_batch = y_batch.to(
                self.device,
                non_blocking=True
            )

            # -----------------------------
            # Input Checks
            # -----------------------------

            if torch.isnan(X_batch).any():
                raise ValueError("NaN found in X_batch")

            if torch.isinf(X_batch).any():
                raise ValueError("Inf found in X_batch")

            if batch_idx == 0:

                print("\n========== FIRST BATCH ==========")
                print("Shape :", X_batch.shape)
                print("Min   :", X_batch.min().item())
                print("Max   :", X_batch.max().item())
                print("Mean  :", X_batch.mean().item())
                print("Std   :", X_batch.std().item())
                print("=================================\n")

            self.optimizer.zero_grad()

            with torch.amp.autocast(
                device_type="cuda",
                enabled=False
            ):

                outputs = self.model(X_batch)

                if torch.isnan(outputs).any():
                    raise ValueError("NaN detected after LSTM forward pass")

                loss = self.criterion(
                    outputs,
                    y_batch
                )

                if torch.isnan(loss):
                    raise ValueError("Loss became NaN")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip
            )

            self.optimizer.step()

            running_loss += loss.item()

            progress.set_postfix(
                loss=f"{loss.item():.6f}"
            )

        return running_loss / len(self.train_loader)
        # ---------------------------------------------------

    def validate(self):

        self.model.eval()

        running_loss = 0.0

        with torch.no_grad():

            progress = tqdm(
                self.valid_loader,
                desc="Validation",
                leave=False
            )

            for X_batch, y_batch in progress:

                X_batch = X_batch.to(
                    self.device,
                    non_blocking=True
                )

                y_batch = y_batch.to(
                    self.device,
                    non_blocking=True
                )

                outputs = self.model(X_batch)

                loss = self.criterion(
                    outputs,
                    y_batch
                )

                running_loss += loss.item()

                progress.set_postfix(
                    loss=f"{loss.item():.6f}"
                )

        return running_loss / len(self.valid_loader)

    # ---------------------------------------------------

    def fit(self):

        print("\n" + "=" * 60)
        print("Starting Training...")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(self.epochs):

            train_loss = self.train_one_epoch()

            valid_loss = self.validate()

            self.history["train_loss"].append(train_loss)
            self.history["valid_loss"].append(valid_loss)

            self.scheduler.step(valid_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]

            print(
                f"\nEpoch [{epoch+1}/{self.epochs}] "
                f"| Train Loss: {train_loss:.6f} "
                f"| Valid Loss: {valid_loss:.6f} "
                f"| LR: {current_lr:.6f}"
            )

            if valid_loss < self.best_loss:

                self.best_loss = valid_loss
                self.counter = 0

                self.save_checkpoint()

                print("✅ Best model saved!")

            else:

                self.counter += 1

                print(
                    f"No improvement ({self.counter}/{self.patience})"
                )

            if self.counter >= self.patience:

                print("\n🛑 Early stopping triggered!")

                break

        elapsed = time.time() - start_time

        print("\n" + "=" * 60)
        print("TRAINING COMPLETED!")
        print("=" * 60)

        print(f"Best Validation Loss : {self.best_loss:.6f}")
        print(f"Training Time : {elapsed/60:.2f} minutes")
        print(f"Checkpoint Saved : {self.checkpoint_path}")

        print("=" * 60)

        return self.history