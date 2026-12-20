
import requests
from pathlib import Path

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://storage.googleapis.com/"
    "clusterdata_2019_a/"
    "instance_usage-000000000000.json.gz"
)

OUTPUT = DATA_DIR / "instance_usage.json.gz"

print("Checking Google ClusterData 2019...")

try:
    response = requests.get(
        URL,
        stream=True,
        timeout=30
    )

    response.raise_for_status()

    total = 0

    with open(OUTPUT, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)
                total += len(chunk)

    print("Download successful!")
    print("Saved to:", OUTPUT)
    print(f"File size: {total / (1024**2):.2f} MB")

except requests.RequestException as error:
    print("Download failed:", error)

