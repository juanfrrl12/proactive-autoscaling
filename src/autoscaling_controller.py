import os
import numpy as np
import pandas as pd
import joblib

# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = "results/test_predictions.csv"
SEQUENCE_PATH = "data/processed/lstm_sequences.npz"
SCALER_PATH = "models/cpu_scaler.joblib"

INITIAL_INSTANCES = 1
MAX_INSTANCES = 5
COOLDOWN = 2

os.makedirs("results", exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

predictions = pd.read_csv(DATA_PATH)
sequences = np.load(SEQUENCE_PATH)
scaler = joblib.load(SCALER_PATH)

required_columns = ["actual_cpu", "lstm_prediction"]

for column in required_columns:
    if column not in predictions.columns:
        raise ValueError(f"Missing column: {column}")

timestamps = sequences["test_timestamps"]
segments = sequences["test_segments"]
actual_scaled = sequences["y_test"]

if len(predictions) != len(timestamps):
    raise ValueError("Prediction and timestamp counts do not match.")

if len(predictions) != len(segments):
    raise ValueError("Prediction and segment counts do not match.")

# Verify actual CPU values align with the original test targets.
actual_from_sequences = scaler.inverse_transform(
    actual_scaled.reshape(-1, 1)
).flatten()

if not np.allclose(
    predictions["actual_cpu"].to_numpy(),
    actual_from_sequences,
    atol=1e-8
):
    raise ValueError("Test predictions do not align with sequence targets.")

# Reconstruct the threshold from training observations only.
training_data = pd.read_csv("data/processed/cpu_segments.csv")

training_parts = []

for segment_id, group in training_data.groupby("segment_id", sort=True):
    group = group.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(group) * 0.8)
    training_parts.append(group.iloc[:split_index])

training_data = pd.concat(training_parts, ignore_index=True)
THRESHOLD = training_data["cpu_usage"].quantile(0.95)

print(f"CPU threshold: {THRESHOLD:.10f}")

# ==========================================
# SCALING SIMULATION
# ==========================================

results = []

for segment_id in np.unique(segments):

    indices = np.where(segments == segment_id)[0]

    reactive_instances = INITIAL_INSTANCES
    proactive_instances = INITIAL_INSTANCES

    reactive_last_scale = None
    proactive_last_scale = None

    for local_index, global_index in enumerate(indices):

        actual_cpu = float(
            predictions.iloc[global_index]["actual_cpu"]
        )

        predicted_cpu = float(
            predictions.iloc[global_index]["lstm_prediction"]
        )

        # Reactive policy: use current observed CPU.
        reactive_scale_out = (
            actual_cpu > THRESHOLD
            and reactive_instances < MAX_INSTANCES
            and (
                reactive_last_scale is None
                or local_index - reactive_last_scale >= COOLDOWN
            )
        )

        if reactive_scale_out:
            reactive_instances += 1
            reactive_last_scale = local_index

        # Proactive policy: use predicted CPU.
        proactive_scale_out = (
            predicted_cpu > THRESHOLD
            and proactive_instances < MAX_INSTANCES
            and (
                proactive_last_scale is None
                or local_index - proactive_last_scale >= COOLDOWN
            )
        )

        if proactive_scale_out:
            proactive_instances += 1
            proactive_last_scale = local_index

        results.append({
            "segment_id": int(segment_id),
            "timestamp": int(timestamps[global_index]),
            "actual_cpu": actual_cpu,
            "predicted_cpu": predicted_cpu,
            "reactive_scale_out": reactive_scale_out,
            "proactive_scale_out": proactive_scale_out,
            "reactive_instances": reactive_instances,
            "proactive_instances": proactive_instances
        })

results_df = pd.DataFrame(results)

output_path = "results/autoscaling_simulation.csv"
results_df.to_csv(output_path, index=False)

# ==========================================
# SUMMARY
# ==========================================

print("\nAUTOSCALING SIMULATION RESULTS")
print("=" * 55)

for policy in ["reactive", "proactive"]:

    events = results_df[f"{policy}_scale_out"].sum()
    avg_instances = results_df[f"{policy}_instances"].mean()
    max_instances = results_df[f"{policy}_instances"].max()

    print(f"\n{policy.upper()} POLICY")
    print(f"Scale-out actions: {events}")
    print(f"Average instances: {avg_instances:.3f}")
    print(f"Maximum instances: {max_instances}")

print("\nWORKLOAD STATISTICS")
print("=" * 55)
print("Test observations:", len(results_df))
print(
    "Actual CPU threshold breaches:",
    (results_df["actual_cpu"] > THRESHOLD).sum()
)
print(
    "LSTM predicted threshold breaches:",
    (results_df["predicted_cpu"] > THRESHOLD).sum()
)

print("\nSaved:", output_path)
print("\nSimulation completed successfully.")
