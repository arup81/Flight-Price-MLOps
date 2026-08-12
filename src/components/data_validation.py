import json
from pathlib import Path

from src.logger.logger import logger
from src.exception.exception import FlightPriceException
from src.utils.file_io import load_yaml


class DataValidation:

    def __init__(self, dataframe):

        self.df = dataframe

        self.schema = load_yaml("configs/schema.yaml")

        self.report_path = Path("artifacts") / "validation_report.json"

    def validate(self):

        try:

            logger.info("Starting Data Validation")

            report = {}

            expected_columns = self.schema["columns"]

            actual_columns = list(self.df.columns)

            report["missing_columns"] = [
                c for c in expected_columns
                if c not in actual_columns
            ]

            report["duplicate_rows"] = int(self.df.duplicated().sum())

            report["missing_values"] = (
                self.df.isnull().sum().to_dict()
            )

            report["shape"] = list(self.df.shape)

            report["is_valid"] = (
                len(report["missing_columns"]) == 0
            )

            self.report_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(self.report_path, "w") as f:
                json.dump(report, f, indent=4)

            logger.info("Validation Completed")

            return report

        except Exception as e:
            raise FlightPriceException(e, __import__("sys"))