import joblib

from src.configuration.configuration import MODEL_FILE


class ModelLoader:

    @staticmethod
    def load_model():
        return joblib.load(MODEL_FILE)