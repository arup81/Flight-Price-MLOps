from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.entity.prediction_request import PredictionRequest
from src.prediction.predictor import FlightPricePredictor

app = FastAPI(
    title="Flight Price Prediction API",
    version="1.0.0",
    description="Flight Price Prediction using Random Forest Pipeline"
)

predictor = FlightPricePredictor()


@app.get("/")
def home():

    return {
        "message": "Flight Price Prediction API is Running"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        prediction = predictor.predict(
            request.to_dataframe_dict()
        )

        return JSONResponse(
            content={
                "predicted_price": round(prediction, 2)
            }
        )

    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "error": str(e)
            }
        )