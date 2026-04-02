import numpy as np
import pandas as pd

from src.model.trainer import ModelTrainer, TrainedModel


class TestModelTrainer:
    def _make_training_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Simple linear relationship: target = 2*f1 + 3*f2 + noise."""
        rng = np.random.RandomState(42)
        n = 200
        f1 = rng.uniform(0, 10, n)
        f2 = rng.uniform(0, 10, n)
        target = 2 * f1 + 3 * f2 + rng.normal(0, 0.5, n)
        features = pd.DataFrame({"f1": f1, "f2": f2})
        return features, pd.Series(target, name="target")

    def test_train_returns_a_trained_model(self) -> None:
        features, target = self._make_training_data()
        trainer = ModelTrainer(n_estimators=10, random_state=42)

        result = trainer.train(features, target)

        assert isinstance(result, TrainedModel)

    def test_trained_model_can_predict(self) -> None:
        features, target = self._make_training_data()
        trainer = ModelTrainer(n_estimators=10, random_state=42)

        model = trainer.train(features, target)
        predictions = model.predict(features)

        assert predictions.shape[0] == features.shape[0]

    def test_predictions_are_reasonable(self) -> None:
        features, target = self._make_training_data()
        trainer = ModelTrainer(n_estimators=50, random_state=42)

        model = trainer.train(features, target)
        predictions = model.predict(features)

        # On training data, predictions should be close to actuals
        # R-squared > 0.9 means the model explains >90% of variance
        ss_res = np.sum((target - predictions) ** 2)
        ss_tot = np.sum((target - target.mean()) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        assert r_squared > 0.9

    def test_trained_model_exposes_feature_importances(self) -> None:
        features, target = self._make_training_data()
        trainer = ModelTrainer(n_estimators=50, random_state=42)

        model = trainer.train(features, target)

        importances = model.feature_importances()
        assert list(importances.keys()) == ["f1", "f2"]
        # Both features should have non-trivial importance
        assert all(v > 0.1 for v in importances.values())

    def test_hyperparameters_are_configurable(self) -> None:
        features, target = self._make_training_data()

        # 1 tree vs 100 trees should produce different results
        model_1 = ModelTrainer(n_estimators=1, random_state=42).train(features, target)
        model_100 = ModelTrainer(n_estimators=100, random_state=42).train(features, target)

        preds_1 = model_1.predict(features)
        preds_100 = model_100.predict(features)

        # They shouldn't be identical (different hyperparameters)
        assert not np.allclose(preds_1, preds_100)
