"""Generate one simulated reading per machine."""
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from config import SENSOR_COLUMNS

MACHINE_IDS = ["M-001", "M-002", "M-003", "M-004", "M-005", "M-006"]

def generate_readings(seed=None):
    rng = np.random.default_rng(seed)
    rows = []
    for machine_id in MACHINE_IDS:
        # Each machine has a stable baseline; one machine may temporarily run hot.
        severity = {"M-001": 0.1, "M-002": 0.4, "M-003": 0.8,
                    "M-004": 0.2, "M-005": 0.6, "M-006": 0.3}[machine_id]
        temperature = rng.normal(66 + severity * 22, 5)
        vibration = rng.lognormal(np.log(1.8 + severity * 2.2), 0.25)
        pressure = rng.normal(7.0 + severity * 1.1, 0.45)
        speed = rng.normal(1500 - severity * 120, 75)
        current = rng.normal(17 + severity * 6, 1.8)
        values = [temperature, vibration, pressure, speed, current]

        # Simulate occasional missing sensor values; model pipeline imputes them.
        if rng.random() < 0.035:
            values[int(rng.integers(0, len(values)))] = np.nan

        rows.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "machine_id": machine_id,
            **dict(zip(SENSOR_COLUMNS, values)),
        })
    return pd.DataFrame(rows)
