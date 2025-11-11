from pathlib import Path

def ensure_exists(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
