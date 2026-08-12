from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "models"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

LOG_DIR = PROJECT_ROOT / "logs"

CONFIG_DIR = PROJECT_ROOT / "configs"

# Files
DATA_FILE = RAW_DATA_DIR / "flights.csv"

MODEL_FILE = MODEL_DIR / "flight_price_model.pkl"

SCHEMA_FILE = MODEL_DIR / "feature_schema.pkl"