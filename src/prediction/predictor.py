import mlflow

from src.prediction.model_loader import ModelLoader


class FlightPricePredictor:

    def __init__(self):
        # Load your existing trained pipeline
        self.pipeline = ModelLoader.load_model()

        # Your pipeline contains:
        # preprocessor
        # regressor
        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.model = self.pipeline.named_steps["regressor"]

    @mlflow.trace(name="preprocess_input")
    def preprocess(self, data):
        return self.preprocessor.transform(data)

    @mlflow.trace(name="model_prediction")
    def model_prediction(self, data):
        return self.model.predict(data)

    @mlflow.trace(name="flight_price_prediction")
    def predict(self, data):

        # Step 1: preprocessing
        processed_data = self.preprocess(data)

        # Step 2: prediction
        prediction = self.model_prediction(processed_data)

        # Return single prediction
        return float(prediction[0])