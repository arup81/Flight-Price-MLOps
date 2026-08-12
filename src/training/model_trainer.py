import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


class ModelTrainer:

    def __init__(self):

        self.model_path = "models/flight_price_model.pkl"
        self.schema_path = "models/feature_schema.pkl"
        self.data_path = "data/flights.csv"

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("Flight Price Prediction")

    def log_existing_model(self):

        model = joblib.load(self.model_path)

        df = pd.read_csv(self.data_path)

        X = df.drop("price", axis=1)
        y = df["price"]

        predictions = model.predict(X)

        rmse = mean_squared_error(y, predictions) ** 0.5
        mae = mean_absolute_error(y, predictions)
        r2 = r2_score(y, predictions)

        input_example = X.head(5)

        with mlflow.start_run():

            #############################
            # Parameters
            #############################

            mlflow.log_param("Algorithm", "RandomForestRegressor")
            mlflow.log_param("Estimators", 50)
            mlflow.log_param("MaxDepth", 15)

            #############################
            # Metrics
            #############################

            mlflow.log_metric("RMSE", rmse)
            mlflow.log_metric("MAE", mae)
            mlflow.log_metric("R2_Score", r2)

            #############################
            # Tags
            #############################

            mlflow.set_tag("Project", "Flight Price Prediction")

            #############################
            # Model
            #############################

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="flight_price_model",
                serialization_format="pickle",
                input_example=input_example
            )

            #############################
            # Artifacts
            #############################

            mlflow.log_artifact(self.schema_path)

            print("=" * 60)
            print("Model Logged Successfully")
            print(f"RMSE : {rmse:.4f}")
            print(f"MAE  : {mae:.4f}")
            print(f"R2   : {r2:.4f}")
            print("=" * 60)