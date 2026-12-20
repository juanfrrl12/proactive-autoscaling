import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

PREDICTION_PATH = "results/autoscaling_calibrated_simulation.csv"
OUTPUT_DIR = "results/figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD RESULTS
# ==========================================

df = pd.read_csv(PREDICTION_PATH)

required_columns = [
    "actual_cpu",
    "lstm_prediction",
    "calibrated_prediction",
    "reactive_breach_detected",
    "raw_lstm_breach_detected",
    "calibrated_lstm_breach_detected"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Reconstruct threshold from training data only.
training = pd.read_csv("data/processed/cpu_segments.csv")

training_parts = []

for segment_id, group in training.groupby("segment_id", sort=True):
    group = group.sort_values("timestamp")
    split = int(len(group) * 0.8)
    training_parts.append(group.iloc[:split])

training = pd.concat(training_parts, ignore_index=True)
threshold = training["cpu_usage"].quantile(0.95)

# Use observation index rather than timestamps because
# the test set contains separate workload segments.
x = np.arange(len(df))

# ==========================================
# FIGURE 1: FULL TEST SET
# ==========================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    x,
    df["actual_cpu"],
    label="Actual CPU",
    linewidth=1.2,
    alpha=0.8
)

ax.plot(
    x,
    df["lstm_prediction"],
    label="Raw LSTM",
    linewidth=1.2
)

ax.plot(
    x,
    df["calibrated_prediction"],
    label="Calibrated LSTM",
    linewidth=1.2
)

ax.axhline(
    threshold,
    linestyle="--",
    linewidth=1.5,
    label="95th percentile training threshold"
)

ax.set_title("CPU Forecasting and Threshold Detection")
ax.set_xlabel("Test observation")
ax.set_ylabel("CPU utilisation (trace units)")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    f"{OUTPUT_DIR}/final_cpu_prediction_comparison.png",
    dpi=300
)
plt.close(fig)

# ==========================================
# FIGURE 2: ACTUAL THRESHOLD BREACHES
# ==========================================

actual_breaches = df["actual_cpu"] > threshold

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    x,
    df["actual_cpu"],
    label="Actual CPU",
    linewidth=1.2
)

ax.plot(
    x,
    df["lstm_prediction"],
    label="Raw LSTM",
    linewidth=1.0
)

ax.plot(
    x,
    df["calibrated_prediction"],
    label="Calibrated LSTM",
    linewidth=1.0
)

ax.axhline(
    threshold,
    linestyle="--",
    linewidth=1.5,
    label="CPU threshold"
)

ax.scatter(
    x[actual_breaches],
    df.loc[actual_breaches, "actual_cpu"],
    marker="x",
    s=35,
    label="Actual threshold breaches"
)

ax.set_title("LSTM Performance During High CPU Utilisation")
ax.set_xlabel("Test observation")
ax.set_ylabel("CPU utilisation (trace units)")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(
    f"{OUTPUT_DIR}/final_cpu_threshold_breaches.png",
    dpi=300
)
plt.close(fig)

print("Final evaluation figures generated:")
print(f"- {OUTPUT_DIR}/final_cpu_prediction_comparison.png")
print(f"- {OUTPUT_DIR}/final_cpu_threshold_breaches.png")
print("Threshold:", threshold)
print("Actual threshold breaches:", int(actual_breaches.sum()))
