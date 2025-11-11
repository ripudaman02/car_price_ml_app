from pathlib import Path
import pandas as pd
from .validation import ensure_exists

def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    ensure_exists(path)
    return pd.read_csv(path)

def save_artifact(obj, path: str | Path):
    from joblib import dump
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(obj, path)

def load_artifact(path: str | Path):
    from joblib import load
    path = Path(path)
    ensure_exists(path)
    return load(path)
