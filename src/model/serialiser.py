from pathlib import Path

import joblib

from src.model.trainer import TrainedModel


class ModelSerialiser:
    """Saves and loads TrainedModel instances to/from disk using joblib."""

    def save(self, model: TrainedModel, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        return path

    def load(self, path: Path) -> TrainedModel:
        return joblib.load(path)  # type: ignore[no-any-return]
