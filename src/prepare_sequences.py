import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

INPUT = "data/processed/cpu_segments.csv"
OUTPUT = "data/processed"
MODEL_DIR = "models"

LOOKBACK = 12
TRAIN_RATIO = 0.80

os.makedirs(OUTPUT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(INPUT)
df = df.sort_values(["segment_id", "timestamp"]).reset_index(drop=True)

# Split each continuous segment chronologically.
segments = []

for segment_id, group in df.groupby("segment_id"):
    group = group.sort_values("timestamp").reset_index(drop=True)

    values = group["cpu_usage"].to_numpy(dtype=np.float32)
    timestamps = group["timestamp"].to_numpy()

    split_index = int(len(group) * TRAIN_RATIO)

    if split_index <= LOOKBACK:
        raise ValueError(f"Segment {segment_id} is too short.")

    segments.append({
        "segment_id": int(segment_id),
        "values": values,
        "timestamps": timestamps,
        "split_index": split_index
    })

# Fit scaler exclusively on training observations.
training_values = np.concatenate([
    segment["values"][:segment["split_index"]]
    for segment in segments
]).reshape(-1, 1)

scaler = MinMaxScaler()
scaler.fit(training_values)

joblib.dump(scaler, f"{MODEL_DIR}/cpu_scaler.joblib")

X_train, y_train = [], []
X_test, y_test = [], []

train_timestamps, test_timestamps = [], []
train_segments, test_segments = [], []

for segment in segments:
    segment_id = segment["segment_id"]
    values = segment["values"]
    timestamps = segment["timestamps"]
    split_index = segment["split_index"]

    scaled = scaler.transform(
        values.reshape(-1, 1)
    ).flatten()

    # Training targets: observations before the split.
    for i in range(LOOKBACK, split_index):
        X_train.append(scaled[i - LOOKBACK:i])
        y_train.append(scaled[i])
        train_timestamps.append(timestamps[i])
        train_segments.append(segment_id)

    # Testing targets: observations after the split.
    # Historical context may include the final training observations.
    for i in range(split_index, len(scaled)):
        X_test.append(scaled[i - LOOKBACK:i])
        y_test.append(scaled[i])
        test_timestamps.append(timestamps[i])
        test_segments.append(segment_id)

# Convert to LSTM input format: samples, timesteps, features.
X_train = np.asarray(X_train, dtype=np.float32).reshape(-1, LOOKBACK, 1)
X_test = np.asarray(X_test, dtype=np.float32).reshape(-1, LOOKBACK, 1)

y_train = np.asarray(y_train, dtype=np.float32)
y_test = np.asarray(y_test, dtype=np.float32)

# Save prepared data and metadata.
np.savez_compressed(
    f"{OUTPUT}/lstm_sequences.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    train_timestamps=np.asarray(train_timestamps),
    test_timestamps=np.asarray(test_timestamps),
    train_segments=np.asarray(train_segments),
    test_segments=np.asarray(test_segments)
)

metadata = {
    "lookback": LOOKBACK,
    "forecast_horizon": 1,
    "sampling_interval_minutes": 5,
    "train_ratio": TRAIN_RATIO,
    "normalization": "MinMaxScaler fitted on training observations only",
    "segments": len(segments),
    "training_observations_before_sequences": len(training_values),
    "scaler_min": float(scaler.data_min_[0]),
    "scaler_max": float(scaler.data_max_[0])
}

with open(f"{OUTPUT}/sequence_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("=" * 65)
print("LSTM SEQUENCE PREPARATION")
print("=" * 65)

print("\nSegment split summary:")

for segment in segments:
    n = len(segment["values"])
    split = segment["split_index"]

    print(
        f"Segment {segment['segment_id']}: "
        f"{n} observations | "
        f"{split} training | "
        f"{n - split} testing"
    )

print("\nFinal dataset shapes:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test: ", X_test.shape)
print("y_test: ", y_test.shape)

print("\nScaler fitted on training data only:")
print("Training minimum:", scaler.data_min_[0])
print("Training maximum:", scaler.data_max_[0])

print("\nFiles saved:")
print("- data/processed/lstm_sequences.npz")
print("- data/processed/sequence_metadata.json")
print("- models/cpu_scaler.joblib")

print("\nSequence preparation completed successfully.")
