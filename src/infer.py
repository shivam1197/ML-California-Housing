import joblib
import pandas as pd
from pathlib import Path

DEFAULT_MODEL_PATH = Path("models/rf_model.pkl")


def load_bundle(path: str | Path = DEFAULT_MODEL_PATH):
    bundle = joblib.load(path)
    return bundle["model"], bundle["feature_names"]


def predict_df(df: pd.DataFrame, model, feature_names):
    # enforce training schema / column order
    X = df[feature_names]
    return model.predict(X)
