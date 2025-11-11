from pathlib import Path
import pandas as pd
from ..config import load_config
from ..logger import get_logger
from ..exceptions import AppException
from ..utils.io import read_csv
from ..models.train import train_model

def main():
    cfg = load_config()
    logger = get_logger("train", str(cfg.log_dir), cfg.log_level)
    logger.info("Loading data from %s", cfg.data_path)
    try:
        df = read_csv(cfg.data_path)
        if cfg.target_column not in df.columns:
            raise AppException(f"TARGET_COLUMN '{cfg.target_column}' not found in data columns: {df.columns.tolist()}" )
        meta = train_model(df, cfg.target_column, str(cfg.artifacts_dir),
                           cfg.model_params, cfg.preprocess_cfg, cfg.test_size, cfg.random_state)
        logger.info("Training complete. Validation R2: %.4f", meta.get("valid_r2", float('nan')))
        logger.info("Artifacts saved under %s", cfg.artifacts_dir)
    except Exception as e:
        logger.exception("Training failed: %s", e)
        raise AppException("Training pipeline failed", e)

if __name__ == "__main__":
    main()
