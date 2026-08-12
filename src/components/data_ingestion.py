import os

from src.logger.logger import logger
from src.exception.exception import FlightPriceException

from src.utils.file_io import load_csv, save_csv

from src.constants import RAW_DATA_PATH, ARTIFACT_DIR


class DataIngestion:

    def __init__(self):

        self.raw_data_path = RAW_DATA_PATH

        self.artifact_data_path = ARTIFACT_DIR / "dataset.csv"

    def initiate_data_ingestion(self):

        try:

            logger.info("Starting Data Ingestion")

            if not os.path.exists(self.raw_data_path):
                raise FileNotFoundError(f"{self.raw_data_path} not found")

            df = load_csv(self.raw_data_path)

            logger.info(f"Dataset Loaded Successfully")

            save_csv(df, self.artifact_data_path)

            logger.info("Dataset Saved into Artifacts")

            return df

        except Exception as e:
            raise FlightPriceException(e, __import__("sys"))