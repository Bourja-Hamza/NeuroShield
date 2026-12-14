
import time
import numpy as np
import pandas as pd

start = time.monotonic()

rng = np.random.default_rng()

iteration = 0

print("=== DATA PROCESSING SIMULATOR ===")

while time.monotonic() - start < 105:

    iteration += 1

    df = pd.DataFrame({
        "cpu": rng.uniform(0, 100, 100000),
        "ram": rng.uniform(0, 100, 100000),
        "connections": rng.integers(0, 100, 100000),
        "category": rng.integers(0, 5, 100000)
    })

    # Analyse statistique
    statistics = df.describe()

    # Filtrage
    filtered = df[df["cpu"] > 50]

    # Tri
    sorted_data = filtered.sort_values("cpu")

    # Normalisation
    normalized = (df["cpu"] - df["cpu"].mean()) / (
        df["cpu"].std()
    )

    # Agregation
    grouped = df.groupby("category").mean()

    print(
        f"[{iteration}] "
        f"Rows: {len(df)} | "
        f"Filtered: {len(filtered)} | "
        f"CPU Mean: {df['cpu'].mean():.2f}"
    )

    time.sleep(0.7)

print("[+] Data processing completed")
