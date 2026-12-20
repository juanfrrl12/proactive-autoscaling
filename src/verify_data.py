import gzip
import json
import hashlib
import math
from pathlib import Path

DATA_FILE = Path("data/raw/instance_usage.json.gz")

print("=" * 55)
print("GOOGLE CLUSTER TRACE - DATA INTEGRITY CHECK")
print("=" * 55)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

print(f"\nFile size: {DATA_FILE.stat().st_size / 1024**2:.2f} MB")

# Calculate SHA-256 fingerprint
sha256 = hashlib.sha256()

with open(DATA_FILE, "rb") as file:
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        sha256.update(chunk)

print("SHA-256:", sha256.hexdigest())

# Validate every record
total = 0
invalid_json = 0
missing_fields = 0
invalid_timestamps = 0
invalid_cpu = 0
valid_cpu = 0

cpu_min = float("inf")
cpu_max = float("-inf")

required_fields = [
    "start_time",
    "end_time",
    "machine_id",
    "average_usage"
]

print("\nScanning dataset...")

with gzip.open(DATA_FILE, "rt") as file:
    for line in file:
        if not line.strip():
            continue

        try:
            record = json.loads(line)
            total += 1
        except json.JSONDecodeError:
            invalid_json += 1
            continue

        if any(field not in record for field in required_fields):
            missing_fields += 1
            continue

        # Validate timestamps
        try:
            start = float(record["start_time"])
            end = float(record["end_time"])

            if not (
                math.isfinite(start)
                and math.isfinite(end)
                and start >= 0
                and end > start
            ):
                invalid_timestamps += 1

        except (TypeError, ValueError):
            invalid_timestamps += 1

        # Validate CPU usage
        try:
            cpu = float(record["average_usage"]["cpus"])

            if not math.isfinite(cpu) or cpu < 0:
                invalid_cpu += 1
            else:
                valid_cpu += 1
                cpu_min = min(cpu_min, cpu)
                cpu_max = max(cpu_max, cpu)

        except (TypeError, ValueError, KeyError):
            invalid_cpu += 1

print("\n" + "=" * 55)
print("INTEGRITY RESULTS")
print("=" * 55)

print("Total JSON records:", total)
print("Invalid JSON records:", invalid_json)
print("Missing required fields:", missing_fields)
print("Invalid timestamps:", invalid_timestamps)
print("Invalid CPU values:", invalid_cpu)
print("Valid CPU values:", valid_cpu)

if valid_cpu > 0:
    print(f"Minimum CPU usage: {cpu_min:.8f}")
    print(f"Maximum CPU usage: {cpu_max:.8f}")

passed = (
    total > 0
    and invalid_json == 0
    and missing_fields == 0
    and invalid_timestamps == 0
    and invalid_cpu == 0
)

print("\nOVERALL RESULT:", "PASS" if passed else "REVIEW REQUIRED")
print("=" * 55)
