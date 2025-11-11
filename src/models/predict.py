import pandas as pd
from ..utils.io import load_artifact

def predict_from_dicts(records: list[dict], model_path: str):
    pipe = load_artifact(model_path)
    df = pd.DataFrame(records)
    preds = pipe.predict(df)
    return preds.tolist()
