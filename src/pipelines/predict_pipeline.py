from ..config import load_config
from ..logger import get_logger
from ..exceptions import AppException
from ..models.predict import predict_from_dicts
from ..models.model_registry import ModelRegistry

def predict(records: list[dict]):
    cfg = load_config()
    logger = get_logger("predict", str(cfg.log_dir), cfg.log_level)
    try:
        reg = ModelRegistry(cfg.artifacts_dir)
        preds = predict_from_dicts(records, str(reg.model_path))
        logger.info("Prediction requested for %d records", len(records))
        return preds
    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise AppException("Prediction pipeline failed", e)
