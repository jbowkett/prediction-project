import numpy as np
import pandas as pd
from pathlib import Path

from src.data.preprocessor import Preprocessor
from src.features.engineer import FeatureEngineer
from src.model.trainer import ModelTrainer
from src.model.serialiser import ModelSerialiser
from src.inference.predictor import HousingPredictor


class TestHousingPredictor:
    def _create_artefacts(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        """Train a small model and save all artefacts to tmp_path."""
        rng = np.random.RandomState(42)
        n = 100
        features = pd.DataFrame({
            "MedInc": rng.uniform(1, 10, n),
            "HouseAge": rng.uniform(1, 52, n),
            "AveRooms": rng.uniform(3, 10, n),
            "AveBedrms": rng.uniform(0.5, 2, n),
            "Population": rng.uniform(100, 5000, n),
            "AveOccup": rng.uniform(1, 5, n),
            "Latitude": rng.uniform(32, 42, n),
            "Longitude": rng.uniform(-124, -114, n),
        })
        target = pd.Series(rng.uniform(0.5, 5.0, n), name="MedHouseVal")

        engineer = FeatureEngineer()
        engineered = engineer.transform(features)

        preprocessor = Preprocessor()
        scaled = preprocessor.fit_transform(engineered)

        trainer = ModelTrainer(n_estimators=5, random_state=42)
        model = trainer.train(scaled, target)

        serialiser = ModelSerialiser()
        model_path = serialiser.save(model, tmp_path / "model.joblib")

        import joblib
        preprocessor_path = tmp_path / "preprocessor.joblib"
        joblib.dump(preprocessor, preprocessor_path)
        engineer_path = tmp_path / "engineer.joblib"
        joblib.dump(engineer, engineer_path)

        return model_path, preprocessor_path, engineer_path

    def test_predicts_from_raw_features(self, tmp_path: Path) -> None:
        model_path, preprocessor_path, engineer_path = self._create_artefacts(tmp_path)
        predictor = HousingPredictor(model_path, preprocessor_path, engineer_path)

        raw_input = pd.DataFrame({
            "MedInc": [5.0],
            "HouseAge": [30.0],
            "AveRooms": [6.0],
            "AveBedrms": [1.0],
            "Population": [1500.0],
            "AveOccup": [3.0],
            "Latitude": [34.0],
            "Longitude": [-118.0],
        })

        result = predictor.predict(raw_input)

        assert len(result) == 1
        assert result.iloc[0] > 0

    def test_predicts_multiple_rows(self, tmp_path: Path) -> None:
        model_path, preprocessor_path, engineer_path = self._create_artefacts(tmp_path)
        predictor = HousingPredictor(model_path, preprocessor_path, engineer_path)

        raw_input = pd.DataFrame({
            "MedInc": [3.0, 8.0],
            "HouseAge": [20.0, 40.0],
            "AveRooms": [5.0, 8.0],
            "AveBedrms": [1.0, 1.5],
            "Population": [1000.0, 500.0],
            "AveOccup": [3.0, 2.0],
            "Latitude": [34.0, 37.0],
            "Longitude": [-118.0, -122.0],
        })

        result = predictor.predict(raw_input)

        assert len(result) == 2
        assert all(result > 0)

    def test_prediction_series_has_correct_name(self, tmp_path: Path) -> None:
        model_path, preprocessor_path, engineer_path = self._create_artefacts(tmp_path)
        predictor = HousingPredictor(model_path, preprocessor_path, engineer_path)

        raw_input = pd.DataFrame({
            "MedInc": [5.0],
            "HouseAge": [30.0],
            "AveRooms": [6.0],
            "AveBedrms": [1.0],
            "Population": [1500.0],
            "AveOccup": [3.0],
            "Latitude": [34.0],
            "Longitude": [-118.0],
        })

        result = predictor.predict(raw_input)

        assert result.name == "prediction"
