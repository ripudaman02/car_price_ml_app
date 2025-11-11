from pathlib import Path

class ModelRegistry:
    def __init__(self, base_dir: str | Path):
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)

    @property
    def model_path(self) -> Path:
        return self.base / "model.joblib"

    @property
    def preprocessor_path(self) -> Path:
        return self.base / "preprocessor.joblib"

    @property
    def metadata_path(self) -> Path:
        return self.base / "metadata.json"
