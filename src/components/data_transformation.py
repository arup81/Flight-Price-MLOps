from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.logger.logger import logger
from src.exception.exception import FlightPriceException

import sys


class DataTransformation:

    def __init__(self, schema):

        self.numeric_cols = schema["numeric_cols"]
        self.categorical_cols = schema["categorical_cols"]

    def get_preprocessor(self):

        try:

            numeric_transformer = StandardScaler()

            categorical_transformer = OneHotEncoder(
                handle_unknown="ignore"
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "num",
                        numeric_transformer,
                        self.numeric_cols
                    ),
                    (
                        "cat",
                        categorical_transformer,
                        self.categorical_cols
                    )
                ]
            )

            logger.info("Preprocessor Created Successfully")

            return preprocessor

        except Exception as e:

            raise FlightPriceException(e, sys)