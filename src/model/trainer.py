import pandas as pd
from sklearn.ensemble import RandomForestRegressor


class TrainedModel:
    """A model that has been fitted to training data.

    This is the key artefact of the ML workflow — analogous to a compiled,
    optimised JAR. It contains the learned parameters (the decision trees
    and their split rules) and can make predictions on new data.
    """

    def __init__(
        self,
        model: RandomForestRegressor,
        feature_names: list[str],
    ) -> None:
        self._model = model
        self._feature_names = feature_names

    def predict(self, features: pd.DataFrame) -> pd.Series:  # type: ignore[type-arg]
        predictions = self._model.predict(features)
        return pd.Series(predictions, index=features.index, name="prediction")

    def feature_importances(self) -> dict[str, float]:
        """How much each feature contributed to the model's decisions.

        Values sum to 1.0. Higher = more important. This is one of the
        most valuable outputs of training — it tells you which features
        the model actually found useful vs which were noise.
        """
        return dict(zip(
            self._feature_names,
            self._model.feature_importances_,
        ))

    @property
    def sklearn_model(self) -> RandomForestRegressor:
        return self._model


class ModelTrainer:
    """Trains a Random Forest regression model.

    Hyperparameters (things YOU configure before training):
      - n_estimators: number of decision trees in the forest.
        More trees = better accuracy but slower. Like thread pool size.
      - random_state: seed for reproducibility.

    After calling train(), the returned TrainedModel contains the
    learned parameters (things the MODEL figured out from data):
      - Each tree's split rules ("if MedInc > 4.5 and Latitude < 35...")
      - Feature importance weights
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> None:
        self._n_estimators = n_estimators
        self._random_state = random_state

    def train(
        self,
        features: pd.DataFrame,
        target: pd.Series,  # type: ignore[type-arg]
    ) -> TrainedModel:
        model = RandomForestRegressor(
            n_estimators=self._n_estimators,
            random_state=self._random_state,
        )
        model.fit(features, target)
        return TrainedModel(
            model=model,
            feature_names=list(features.columns),
        )
