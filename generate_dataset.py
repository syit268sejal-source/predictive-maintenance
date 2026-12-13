"""Generate a reproducible synthetic historical dataset for demonstration.

The label is a simulated teaching target, not a validated industrial failure model.
In a real deployment, replace it with timestamped maintenance/failure records and
define the label as whether failure occurs in the following 24 hours.
"""
import numpy as np
import pandas as pd
from config import DATA_DIR, SENSOR_COLUMNS

def generate_dataset(rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    temperature = rng.normal(68, 12, rows).clip(25, 125)
    vibration = rng.lognormal(np.log(2.2), 0.48, rows).clip(0.2, 15)
    pressure = rng.normal(7.0, 1.1, rows).clip(2, 12)
    speed = rng.normal(1500, 180, rows).clip(700, 2300)
    current = rng.normal(18, 4, rows).clip(4, 40)

    # A transparent synthetic risk score creates labels for model training.
    risk = (
        0.030 * np.maximum(temperature - 75, 0)
        + 0.22 * np.maximum(vibration - 3.0, 0)
        + 0.12 * np.maximum(pressure - 8.0, 0)
        + 0.018 * np.maximum(np.abs(speed - 1500) - 180, 0)
        + 0.045 * np.maximum(current - 21, 0)
    )
    probability = 1 / (1 + np.exp(-(risk - 1.9)))
    labels = rng.binomial(1, probability)

    df = pd.DataFrame({
        "temperature_c": temperature,
        "vibration_mm_s": vibration,
        "pressure_bar": pressure,
        "rotational_speed_rpm": speed,
        "current_a": current,
        "failure_within_24h": labels,
    })

    # Add a small amount of missing data to make preprocessing meaningful.
    for col in SENSOR_COLUMNS:
        missing_idx = rng.choice(rows, size=max(1, rows // 100), replace=False)
        df.loc[missing_idx, col] = np.nan

    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_DIR / "historical_sensor_data.csv", index=False)
    return df

if __name__ == "__main__":
    data = generate_dataset()
    print(f"Created {len(data):,} synthetic rows.")
    print(data["failure_within_24h"].value_counts(normalize=True).rename("proportion"))
