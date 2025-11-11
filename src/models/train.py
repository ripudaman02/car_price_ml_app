from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from pathlib import Path
import json

from ..data.preprocessing import split_features_target, get_feature_types
from ..data.transform import build_preprocessor
from ..utils.io import save_artifact
from ..models.model_registry import ModelRegistry

def train_model(df, target_col: str, artifacts_dir: str, model_params: dict, preprocess_cfg: dict, test_size: float, random_state: int):
    X, y = split_features_target(df, target_col)
    num_cols, cat_cols = get_feature_types(X)
    preproc = build_preprocessor(num_cols, cat_cols,
                                 imputer_strategy=preprocess_cfg.get("numeric_imputer", "median"),
                                 scale_numeric=preprocess_cfg.get("scale_numeric", True))

    model = RandomForestRegressor(**(model_params or {}))

    pipe = Pipeline([("preprocessor", preproc), ("model", model)])

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=test_size, random_state=random_state)
    pipe.fit(X_train, y_train)
    score = pipe.score(X_valid, y_valid)

    reg = ModelRegistry(artifacts_dir)
    save_artifact(pipe.named_steps["preprocessor"], reg.preprocessor_path)
    # model inside pipeline is already fitted; save whole pipeline for prediction simplicity
    save_artifact(pipe, reg.model_path)

    metadata = {
        "target": target_col,
        "num_features": num_cols,
        "cat_features": cat_cols,
        "valid_r2": float(score),
        "model": "RandomForestRegressor",
        "model_params": model_params,
    }
    Path(reg.metadata_path).write_text(json.dumps(metadata, indent=2))
    return metadata
