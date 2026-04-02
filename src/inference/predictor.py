from pathlib import Path

import joblib
import pandas as pd

from src.data.preprocessor import Preprocessor
from src.features.engineer import FeatureEngineer
from src.model.serialiser import ModelSerialiser
from src.model.trainer import TrainedModel


class HousingPredictor:
    """End-to-end inference pipeline: raw features in, predictions out.

    Loads the serialised artefacts (model, preprocessor, engineer) once
    at construction time, then applies the full pipeline on each call
    to predict(): engineer → scale → predict.
    """

    def __init__(
        self,
        model_path: Path,
        preprocessor_path: Path,
        engineer_path: Path,
    ) -> None:
        serialiser = ModelSerialiser()
        self._model: TrainedModel = serialiser.load(model_path)
        self._preprocessor: Preprocessor = joblib.load(preprocessor_path)
        self._engineer: FeatureEngineer = joblib.load(engineer_path)

    def predict(self, raw_features: pd.DataFrame) -> pd.Series:  # type: ignore[type-arg]
        engineered = self._engineer.transform(raw_features)
        scaled = self._preprocessor.transform(engineered)
        return self._model.predict(scaled)
