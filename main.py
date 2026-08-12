from src.prediction.predictor import FlightPricePredictor

predictor = FlightPricePredictor()

sample = {
    "time": 1.76,
    "distance": 676.53,
    "from": "Recife (PE)",
    "to": "Florianopolis (SC)",
    "flightType": "firstClass",
    "agency": "FlyingDrops"
}

prediction = predictor.predict(sample)

print(f"Predicted Price: {prediction:.2f}")