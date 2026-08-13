import mlflow


# Create/select experiment
experiment = mlflow.set_experiment("Flight-Price-Tracing")

print("Experiment ID:", experiment.experiment_id)


@mlflow.trace(name="flight_price_test")
def test_prediction():

    input_data = {
        "time": 1.76,
        "distance": 676.53,
        "from": "Recife (PE)",
        "to": "Florianopolis (SC)",
        "flightType": "firstClass",
        "agency": "FlyingDrops"
    }

    result = {
        "predicted_price": 1434.38
    }

    return {
        "input": input_data,
        "output": result
    }


if __name__ == "__main__":

    result = test_prediction()

    print("\nPrediction result:")
    print(result)

    print("\nSearching traces...")

    traces = mlflow.search_traces(
        experiment_ids=[experiment.experiment_id]
    )

    print("\nRecorded traces:")
    print(traces)