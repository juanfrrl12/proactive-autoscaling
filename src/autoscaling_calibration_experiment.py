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
RESIDUAL_PATH = "results/validation_residuals.csv"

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
validation = pd.read_csv(RESIDUAL_PATH)

required = ["actual_cpu", "lstm_prediction"]

for column in required:
    if column not in predictions.columns:
        raise ValueError(f"Missing column: {column}")

timestamps = sequences["test_timestamps"]
segments = sequences["test_segments"]

if len(predictions) != len(timestamps):
    raise ValueError("Prediction and timestamp counts do not match.")

if len(predictions) != len(segments):
    raise ValueError("Prediction and segment counts do not match.")

# Verify test targets.
actual_from_sequences = scaler.inverse_transform(
    sequences["y_test"].reshape(-1, 1)
).flatten()

if not np.allclose(
    predictions["actual_cpu"].to_numpy(),
    actual_from_sequences,
    atol=1e-8
):
    raise ValueError("Test targets do not align.")

# ==========================================
# TRAINING THRESHOLD
# ==========================================

training_data = pd.read_csv("data/processed/cpu_segments.csv")

training_parts = []

for segment_id, group in training_data.groupby("segment_id", sort=True):
    group = group.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(group) * 0.8)
    training_parts.append(group.iloc[:split_index])

training_data = pd.concat(training_parts, ignore_index=True)

THRESHOLD = training_data["cpu_usage"].quantile(0.95)

# ==========================================
# VALIDATION-BASED CALIBRATION
# ==========================================

# Positive residual means actual CPU exceeded prediction.
correction = validation["residual"].quantile(0.95)

predictions["calibrated_prediction"] = (
    predictions["lstm_prediction"] + correction
)

print(f"CPU threshold: {THRESHOLD:.10f}")
print(f"Validation correction: {correction:.10f}")

# ==========================================
# THREE-POLICY SIMULATION
# ==========================================

policies = {
    "reactive": "actual_cpu",
    "raw_lstm": "lstm_prediction",
    "calibrated_lstm": "calibrated_prediction"
}

results = []

for segment_id in np.unique(segments):

    indices = np.where(segments == segment_id)[0]

    instances = {
        policy: INITIAL_INSTANCES for policy in policies
    }

    last_scale = {
        policy: None for policy in policies
    }

    for local_index, global_index in enumerate(indices):

        row = predictions.iloc[global_index]
        actual_cpu = float(row["actual_cpu"])

        result = {
            "segment_id": int(segment_id),
            "timestamp": int(timestamps[global_index]),
            "actual_cpu": actual_cpu,
            "lstm_prediction": float(row["lstm_prediction"]),
            "calibrated_prediction": float(
                row["calibrated_prediction"]
            )
        }

        for policy, column in policies.items():

            observed_value = float(row[column])

            # Threshold detection.
            breach_detected = observed_value > THRESHOLD

            # Scaling action with cooldown and instance limit.
            scale_out = (
                breach_detected
                and instances[policy] < MAX_INSTANCES
                and (
                    last_scale[policy] is None
                    or local_index - last_scale[policy] >= COOLDOWN
                )
            )

            if scale_out:
                instances[policy] += 1
                last_scale[policy] = local_index

            result[f"{policy}_breach_detected"] = breach_detected
            result[f"{policy}_scale_out"] = scale_out
            result[f"{policy}_instances"] = instances[policy]

        results.append(result)

results_df = pd.DataFrame(results)

output_path = "results/autoscaling_calibrated_simulation.csv"
results_df.to_csv(output_path, index=False)

# ==========================================
# EVALUATION
# ==========================================

actual_breaches = results_df["actual_cpu"] > THRESHOLD

print("\nTHRESHOLD DETECTION PERFORMANCE")
print("=" * 65)

for policy in policies:

    detected = results_df[f"{policy}_breach_detected"]

    tp = int((actual_breaches & detected).sum())
    fp = int((~actual_breaches & detected).sum())
    fn = int((actual_breaches & ~detected).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    print(f"\n{policy.upper()}")
    print(f"True positives: {tp}")
    print(f"False positives: {fp}")
    print(f"Missed breaches: {fn}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")

# ==========================================
# SCALING SUMMARY
# ==========================================

print("\nSCALING SIMULATION RESULTS")
print("=" * 65)

for policy in policies:

    events = results_df[f"{policy}_scale_out"].sum()
    avg_instances = results_df[f"{policy}_instances"].mean()
    max_instances = results_df[f"{policy}_instances"].max()

    print(f"\n{policy.upper()}")
    print(f"Scale-out actions: {events}")
    print(f"Average instances: {avg_instances:.3f}")
    print(f"Maximum instances: {max_instances}")

print("\nWORKLOAD STATISTICS")
print("=" * 65)
print("Test observations:", len(results_df))
print("Actual threshold breaches:", int(actual_breaches.sum()))

print("\nSaved:", output_path)
print("Calibration experiment completed.")
