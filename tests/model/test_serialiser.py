import numpy as np
import pandas as pd
from pathlib import Path

from src.model.trainer import ModelTrainer
from src.model.serialiser import ModelSerialiser


class TestModelSerialiser:
    def _train_a_model(self) -> tuple:
        rng = np.random.RandomState(42)
        n = 50
        features = pd.DataFrame({"f1": rng.uniform(0, 10, n), "f2": rng.uniform(0, 10, n)})
        target = pd.Series(2 * features["f1"] + 3 * features["f2"])
        trainer = ModelTrainer(n_estimators=5, random_state=42)
        return trainer.train(features, target), features

    def test_saves_model_to_disk(self, tmp_path: Path) -> None:
        model, _ = self._train_a_model()
        serialiser = ModelSerialiser()

        path = serialiser.save(model, tmp_path / "model.joblib")

        assert path.exists()
        assert path.stat().st_size > 0

    def test_loads_model_from_disk(self, tmp_path: Path) -> None:
        model, features = self._train_a_model()
        serialiser = ModelSerialiser()
        path = serialiser.save(model, tmp_path / "model.joblib")

        loaded = serialiser.load(path)

        assert loaded is not None

    def test_loaded_model_produces_same_predictions(self, tmp_path: Path) -> None:
        model, features = self._train_a_model()
        serialiser = ModelSerialiser()
        path = serialiser.save(model, tmp_path / "model.joblib")

        loaded = serialiser.load(path)
        original_preds = model.predict(features)
        loaded_preds = loaded.predict(features)

        pd.testing.assert_series_equal(original_preds, loaded_preds)

    def test_loaded_model_has_feature_importances(self, tmp_path: Path) -> None:
        model, _ = self._train_a_model()
        serialiser = ModelSerialiser()
        path = serialiser.save(model, tmp_path / "model.joblib")

        loaded = serialiser.load(path)

        assert loaded.feature_importances() == model.feature_importances()
