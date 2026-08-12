from mlflow.tracking import MlflowClient

client = MlflowClient()

for exp in client.search_experiments():
    print("=" * 50)
    print("Experiment:", exp.name)
    print("ID:", exp.experiment_id)

    runs = client.search_runs([exp.experiment_id])

    print("Number of Runs:", len(runs))

    for run in runs:
        print("Run ID:", run.info.run_id)
        print("Status:", run.info.status)