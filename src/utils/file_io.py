import os
import joblib
import pandas as pd
import yaml


def load_csv(path):
    return pd.read_csv(path)


def save_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def save_object(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_object(path):
    return joblib.load(path)


def load_yaml(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)