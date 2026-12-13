from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "failure_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
HISTORY_PATH = DATA_DIR / "sensor_history.csv"

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rotational_speed_rpm",
    "current_a",
]
FAILURE_THRESHOLD = 0.70
