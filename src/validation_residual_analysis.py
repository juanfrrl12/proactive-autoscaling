import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

# Configuration
HIDDEN_SIZE = 32
DATA_PATH = "data/processed/lstm_sequences.npz"
MODEL_PATH = "models/lstm_cpu.pt"
SCALER_PATH = "models/cpu_scaler.joblib"
OUTPUT_PATH = "results/validation_residuals.csv"

# Reproduce the exact model architecture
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
        return self.fc(output[:, -1, :]).squeeze(-1)


# Load training sequences
data = np.load(DATA_PATH)
X = data["X_train"]
y = data["y_train"]
segments = data["train_segments"]

# Reproduce chronological 85/15 split within each segment
val_indices = []

for segment_id in np.unique(segments):
    indices = np.where(segments == segment_id)[0]
    split = int(len(indices) * 0.85)
    val_indices.extend(indices[split:])

val_indices = np.asarray(val_indices)

X_val = torch.tensor(X[val_indices], dtype=torch.float32)

# Load trained model
model = CPUForecaster(HIDDEN_SIZE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
)
model.eval()

with torch.no_grad():
    predictions_scaled = model(X_val).numpy()

# Convert predictions and actual values back to original CPU scale
scaler = joblib.load(SCALER_PATH)

actual = scaler.inverse_transform(
    y[val_indices].reshape(-1, 1)
).flatten()

predicted = scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).flatten()

# Positive residual means the model underpredicted
residuals = actual - predicted

results = pd.DataFrame({
    "segment_id": segments[val_indices],
    "actual_cpu": actual,
    "predicted_cpu": predicted,
    "residual": residuals
})

results.to_csv(OUTPUT_PATH, index=False)

print("=" * 60)
print("VALIDATION RESIDUAL ANALYSIS")
print("=" * 60)

print("Validation observations:", len(results))
print("Underpredictions:", np.sum(residuals > 0))
print("Overpredictions:", np.sum(residuals < 0))
print("Mean residual:", np.mean(residuals))
print("Median residual:", np.median(residuals))
print("90th percentile:", np.quantile(residuals, 0.90))
print("95th percentile:", np.quantile(residuals, 0.95))
print("99th percentile:", np.quantile(residuals, 0.99))
print("Maximum residual:", np.max(residuals))

print("\nSaved:", OUTPUT_PATH)
