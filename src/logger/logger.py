import logging
from pathlib import Path

from src.configuration.configuration import LOG_DIR

Path(LOG_DIR).mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "flight_price.log"

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("FlightPricePrediction")