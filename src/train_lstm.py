import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
HIDDEN_SIZE = 32
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 10
VALIDATION_RATIO = 0.15

DATA_PATH = "data/processed/lstm_sequences.npz"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

# --------------------------------------------------
# Load prepared sequences
# --------------------------------------------------

data = np.load(DATA_PATH)

X = data["X_train"]
y = data["y_train"]
segments = data["train_segments"]

# Split each segment chronologically into training
# and validation subsets.

train_indices = []
val_indices = []

for segment_id in np.unique(segments):
    indices = np.where(segments == segment_id)[0]
    split = int(len(indices) * (1 - VALIDATION_RATIO))

    train_indices.extend(indices[:split])
    val_indices.extend(indices[split:])

train_indices = np.asarray(train_indices)
val_indices = np.asarray(val_indices)

X_train = torch.tensor(X[train_indices], dtype=torch.float32)
y_train = torch.tensor(y[train_indices], dtype=torch.float32)

X_val = torch.tensor(X[val_indices], dtype=torch.float32)
y_val = torch.tensor(y[val_indices], dtype=torch.float32)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

# --------------------------------------------------
# Define LSTM model
# --------------------------------------------------

class CPUForecaster(nn.Module):
    def __init__(self, hidden_size=32):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        last_output = output[:, -1, :]
        prediction = self.fc(last_output)
        return prediction.squeeze(-1)


model = CPUForecaster(HIDDEN_SIZE).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------------------------
# Train with early stopping
# --------------------------------------------------

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

history = []

print("=" * 65)
print("LSTM TRAINING")
print("=" * 65)

print("Device:", device)
print("Training sequences:", len(X_train))
print("Validation sequences:", len(X_val))
print("Model parameters:", sum(p.numel() for p in model.parameters()))

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()
    total_train_loss = 0.0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()

        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(batch_X)

    train_loss = total_train_loss / len(X_train)

    model.eval()

    with torch.no_grad():
        val_predictions = model(X_val)
        val_loss = criterion(val_predictions, y_val).item()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
        f"Train MSE: {train_loss:.8f} | "
        f"Validation MSE: {val_loss:.8f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            f"{MODEL_DIR}/lstm_cpu.pt"
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break

# --------------------------------------------------
# Save training results
# --------------------------------------------------

pd.DataFrame(history).to_csv(
    f"{RESULT_DIR}/lstm_training_history.csv",
    index=False
)

print("\n" + "=" * 65)
print("TRAINING COMPLETED")
print("=" * 65)

print("Best epoch:", best_epoch)
print("Best validation MSE:", best_val_loss)
print("Model saved: models/lstm_cpu.pt")
print("History saved: results/lstm_training_history.csv")
