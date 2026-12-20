import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)

# Load experiment results.
history = pd.read_csv("results/lstm_training_history.csv")
comparison = pd.read_csv("results/model_comparison.csv")
predictions = pd.read_csv("results/test_predictions.csv")

# Figure 1: Training and validation loss.
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["train_loss"], label="Training")
plt.plot(history["epoch"], history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("LSTM Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/training_loss.png", dpi=300)
plt.close()

# Figure 2: Actual versus predicted CPU usage.
# Display the first 300 test observations for readability.
n = min(300, len(predictions))
plt.figure(figsize=(10, 5))
plt.plot(
    range(n), predictions["actual_cpu"].iloc[:n],
    label="Actual", linewidth=1.5
)
plt.plot(
    range(n), predictions["lstm_prediction"].iloc[:n],
    label="LSTM", linewidth=1
)
plt.plot(
    range(n), predictions["linear_regression_prediction"].iloc[:n],
    label="Linear Regression", linewidth=1
)
plt.xlabel("Test Observation")
plt.ylabel("CPU Usage")
plt.title("Actual vs Predicted CPU Usage")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/prediction_comparison.png", dpi=300)
plt.close()

# Figure 3: RMSE comparison.
plt.figure(figsize=(8, 5))
plt.bar(comparison["Model"], comparison["RMSE"])
plt.ylabel("Root Mean Squared Error")
plt.title("Forecasting Model RMSE Comparison")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/model_rmse.png", dpi=300)
plt.close()

print("Figures generated successfully:")
print("1. results/figures/training_loss.png")
print("2. results/figures/prediction_comparison.png")
print("3. results/figures/model_rmse.png")
