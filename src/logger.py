import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

def get_logger(name: str, log_dir: str = "./logs", level: str = "INFO"):
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if not logger.handlers:
        log_file = os.path.join(log_dir, f"{name}.log")

        # File handler
        fh = RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=5)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            "%Y-%m-%d %H:%M:%S"
        )
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        # Stream handler (console + Streamlit)
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

    return logger

