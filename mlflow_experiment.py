import mlflow
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.prediction.model_loader import ModelLoader


# ============================================================
# 1. MLflow configuration
# ============================================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Flight-Price-Prediction")


# ============================================================
# 2. Load existing trained pipeline
# ============================================================

pipeline = ModelLoader.load_model()

print()
print("Model loaded successfully.")
print("Pipeline steps:")
print(pipeline.named_steps)


# ============================================================
# 3. Load actual flight dataset
# ============================================================

DATA_PATH = "data/flights.csv"

df = pd.read_csv(DATA_PATH)

print()
print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)


# ============================================================
# 4. Separate features and target
# ============================================================

X = df.drop(columns=["price"])

y = df["price"]


# ============================================================
# 5. Create REAL test dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print()
print("==========================================")
print("DATASET SPLIT")
print("==========================================")

print("Total samples :", len(df))
print("Training      :", len(X_train))
print("Testing       :", len(X_test))


# ============================================================
# 6. Start MLflow experiment
# ============================================================

with mlflow.start_run(
    run_name="Flight-Price-Test-Evaluation"
):

    print()
    print("==========================================")
    print("MLflow Run Started")
    print("==========================================")

    run_id = mlflow.active_run().info.run_id

    print("Run ID:", run_id)


    # ========================================================
    # 7. Model prediction on TEST DATA ONLY
    # ========================================================

    predictions = pipeline.predict(X_test)


    # ========================================================
    # 8. Calculate evaluation metrics
    # ========================================================

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )


    # ========================================================
    # 9. Get model parameters
    # ========================================================

    regressor = pipeline.named_steps["regressor"]


    # ========================================================
    # 10. Log parameters
    # ========================================================

    mlflow.log_param(
        "model_type",
        "RandomForestRegressor"
    )

    mlflow.log_param(
        "n_estimators",
        regressor.n_estimators
    )

    mlflow.log_param(
        "max_depth",
        regressor.max_depth
    )

    mlflow.log_param(
        "random_state",
        regressor.random_state
    )

    mlflow.log_param(
        "test_size",
        0.20
    )

    mlflow.log_param(
        "dataset",
        "data/flights.csv"
    )


    # ========================================================
    # 11. Log metrics
    # ========================================================

    mlflow.log_metric(
        "MAE",
        float(mae)
    )

    mlflow.log_metric(
        "RMSE",
        float(rmse)
    )

    mlflow.log_metric(
        "R2",
        float(r2)
    )


    # ========================================================
    # 12. Add tags
    # ========================================================

    mlflow.set_tag(
        "project",
        "Flight Price Prediction"
    )

    mlflow.set_tag(
        "evaluation_type",
        "held_out_test_set"
    )


    # ========================================================
    # 13. Print results
    # ========================================================

    print()
    print("==========================================")
    print("MODEL EVALUATION")
    print("==========================================")

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    print()
    print("==========================================")
    print("MLflow Metrics Logged")
    print("==========================================")

    print("MAE  =", mae)
    print("RMSE =", rmse)
    print("R2   =", r2)

    print()
    print("Run ID:", run_id)

    print()
    print("==========================================")
    print("MLflow Run Completed")
    print("==========================================")