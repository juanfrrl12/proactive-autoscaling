import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

DATA_PATH = "data/processed/lstm_sequences.npz"
MODEL_PATH = "models/lstm_cpu.pt"
SCALER_PATH = "models/cpu_scaler.joblib"

os.makedirs("results", exist_ok=True)

# --------------------------------------------------
# Load data
# --------------------------------------------------

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_test = data["X_test"]
y_test = data["y_test"]
segments = data["train_segments"]

scaler = joblib.load(SCALER_PATH)

# Reproduce the same chronological training/validation split.
train_indices = []

for segment_id in np.unique(segments):
    indices = np.where(segments == segment_id)[0]
    split = int(len(indices) * 0.85)
    train_indices.extend(indices[:split])

train_indices = np.asarray(train_indices)

# Convert normalized values back to original CPU scale.
y_true = scaler.inverse_transform(
    y_test.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# Define LSTM architecture
# --------------------------------------------------

class CPUForecaster(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :]).squeeze(-1)


model = CPUForecaster()
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)
model.eval()

# --------------------------------------------------
# LSTM predictions
# --------------------------------------------------

with torch.no_grad():
    X_tensor = torch.tensor(X_test, dtype=torch.float32)
    lstm_scaled = model(X_tensor).numpy()

lstm_predictions = scaler.inverse_transform(
    lstm_scaled.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# Persistence baseline
# --------------------------------------------------

persistence_scaled = X_test[:, -1, 0]

persistence_predictions = scaler.inverse_transform(
    persistence_scaled.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# Moving-average baseline (last 3 observations)
# --------------------------------------------------

moving_average_scaled = X_test[:, -3:, 0].mean(axis=1)

moving_average_predictions = scaler.inverse_transform(
    moving_average_scaled.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# Linear regression baseline
# --------------------------------------------------

X_lr_train = X_train[train_indices].reshape(
    len(train_indices), -1
)

y_lr_train = y_train[train_indices]

X_lr_test = X_test.reshape(len(X_test), -1)

linear_model = LinearRegression()
linear_model.fit(X_lr_train, y_lr_train)

linear_scaled = linear_model.predict(X_lr_test)

linear_predictions = scaler.inverse_transform(
    linear_scaled.reshape(-1, 1)
).flatten()

# --------------------------------------------------
# Calculate evaluation metrics
# --------------------------------------------------

predictions = {
    "LSTM": lstm_predictions,
    "Persistence": persistence_predictions,
    "Moving Average": moving_average_predictions,
    "Linear Regression": linear_predictions
}

results = []

for name, predicted in predictions.items():
    mae = mean_absolute_error(y_true, predicted)
    rmse = np.sqrt(mean_squared_error(y_true, predicted))
    r2 = r2_score(y_true, predicted)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print(f"MAE:  {mae:.10f}")
    print(f"RMSE: {rmse:.10f}")
    print(f"R2:   {r2:.6f}")

# --------------------------------------------------
# Save results
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values("RMSE")

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

prediction_df = pd.DataFrame({
    "actual_cpu": y_true,
    "lstm_prediction": lstm_predictions,
    "persistence_prediction": persistence_predictions,
    "moving_average_prediction": moving_average_predictions,
    "linear_regression_prediction": linear_predictions
})

prediction_df.to_csv(
    "results/test_predictions.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nBest model by RMSE:", results_df.iloc[0]["Model"])

print("\nSaved:")
print("- results/model_comparison.csv")
print("- results/test_predictions.csv")
