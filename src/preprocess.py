import gzip
import json
from pathlib import Path

import pandas as pd

RAW_FILE = Path("data/raw/instance_usage.json.gz")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "cpu_timeseries.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CPU TIME SERIES PREPROCESSING")
print("=" * 60)

# --------------------------------------------------
# 1. Count records for each machine
# --------------------------------------------------
print("\nPass 1: Counting machine records...")

machine_counts = {}

with gzip.open(RAW_FILE, "rt") as file:
    for line in file:
        if not line.strip():
            continue

        record = json.loads(line)
        machine_id = str(record["machine_id"])

        machine_counts[machine_id] = (
            machine_counts.get(machine_id, 0) + 1
        )

print("Total machines:", len(machine_counts))

selected_machine = max(machine_counts, key=machine_counts.get)

print("Selected machine:", selected_machine)
print("Available records:", machine_counts[selected_machine])

# --------------------------------------------------
# 2. Extract selected machine records
# --------------------------------------------------
print("\nPass 2: Extracting CPU observations...")

records = []

with gzip.open(RAW_FILE, "rt") as file:
    for line in file:
        if not line.strip():
            continue

        record = json.loads(line)

        if str(record["machine_id"]) == selected_machine:
            records.append({
                "machine_id": str(record["machine_id"]),
                "collection_id": record["collection_id"],
                "instance_index": record["instance_index"],
                "start_time": int(record["start_time"]),
                "end_time": int(record["end_time"]),
                "cpu_usage": float(record["average_usage"]["cpus"])
            })

df = pd.DataFrame(records)

# --------------------------------------------------
# 3. Remove exact duplicate observations only
# --------------------------------------------------
before = len(df)

identity_columns = [
    "machine_id",
    "collection_id",
    "instance_index",
    "start_time",
    "end_time"
]

df = df.drop_duplicates(
    subset=identity_columns,
    keep="first"
).copy()

print("\nExact duplicates removed:", before - len(df))

# --------------------------------------------------
# 4. Sort chronologically
# --------------------------------------------------
df = df.sort_values(
    ["start_time", "end_time", "collection_id", "instance_index"]
).reset_index(drop=True)

# --------------------------------------------------
# 5. Inspect time intervals
# --------------------------------------------------
df["duration"] = df["end_time"] - df["start_time"]

df["time_difference"] = df["start_time"].diff()

print("\nRecord duration statistics:")
print(df["duration"].describe())

print("\nTimestamp difference statistics:")
print(df["time_difference"].dropna().describe())

print(
    "Non-positive timestamp differences:",
    int((df["time_difference"].dropna() <= 0).sum())
)

print(
    "Overlapping intervals:",
    int((df["start_time"].iloc[1:].to_numpy()
         < df["end_time"].iloc[:-1].to_numpy()).sum())
)

# --------------------------------------------------
# 6. Save extracted observations
# --------------------------------------------------
clean_df = df[
    [
        "machine_id",
        "collection_id",
        "instance_index",
        "start_time",
        "end_time",
        "cpu_usage"
    ]
].copy()

clean_df.to_csv(OUTPUT_FILE, index=False)

# --------------------------------------------------
# 7. Summary
# --------------------------------------------------
print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print("=" * 60)

print("Selected machine:", selected_machine)
print("Final observations:", len(clean_df))
print("Unique collections:", clean_df["collection_id"].nunique())
print("Unique instances:", clean_df["instance_index"].nunique())
print("Missing CPU values:", clean_df["cpu_usage"].isna().sum())
print("CPU minimum:", clean_df["cpu_usage"].min())
print("CPU maximum:", clean_df["cpu_usage"].max())
print("Saved to:", OUTPUT_FILE)

print("\nFirst five observations:")
print(clean_df.head().to_string(index=False))

print("\nPREPROCESSING STAGE 1 COMPLETE")
print("=" * 60)
