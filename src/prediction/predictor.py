import pandas as pd

from src.prediction.model_loader import ModelLoader
from src.exception.exception import FlightPriceException
import sys


class FlightPricePredictor:

    def __init__(self):
        self.model = ModelLoader.load_model()

    def predict(self, input_data: dict):

        try:

            df = pd.DataFrame([input_data])

            prediction = self.model.predict(df)

            return float(prediction[0])

        except Exception as e:

            raise FlightPriceException(e, sys)