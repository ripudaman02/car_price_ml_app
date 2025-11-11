from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv
import yaml

load_dotenv()

@dataclass(frozen=True)
class AppConfig:
    data_path: Path = Path(os.getenv("DATA_PATH", "./data/cars.csv"))
    target_column: str = os.getenv("TARGET_COLUMN", "price")
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", "./artifacts"))
    log_dir: Path = Path(os.getenv("LOG_DIR", "./logs"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    app_title: str = os.getenv("APP_TITLE", "Car Price Predictor")

    # from yaml
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    model_name: str = "RandomForestRegressor"
    model_params: dict = None
    preprocess_cfg: dict = None
    eda_cfg: dict = None

def load_config(config_file: str = "./configs/config.yaml") -> AppConfig:
    cfg = AppConfig()
    with open(config_file, "r") as f:
        y = yaml.safe_load(f)
    return AppConfig(
        data_path=Path(os.getenv("DATA_PATH", str(cfg.data_path))),
        target_column=os.getenv("TARGET_COLUMN", cfg.target_column),
        artifacts_dir=Path(os.getenv("ARTIFACTS_DIR", str(cfg.artifacts_dir))),
        log_dir=Path(os.getenv("LOG_DIR", str(cfg.log_dir))),
        log_level=os.getenv("LOG_LEVEL", cfg.log_level),
        app_title=os.getenv("APP_TITLE", cfg.app_title),
        random_state=y.get("random_state", cfg.random_state),
        test_size=y.get("test_size", cfg.test_size),
        cv_folds=y.get("cv_folds", cfg.cv_folds),
        model_name=y.get("model", {}).get("name", cfg.model_name),
        model_params=y.get("model", {}).get("params", {}),
        preprocess_cfg=y.get("preprocess", {}),
        eda_cfg=y.get("eda", {}),
    )
