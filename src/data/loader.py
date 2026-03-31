from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_california_housing


@dataclass(frozen=True)
class HousingDataset:
    """The raw dataset loaded into typed containers."""
    features: pd.DataFrame
    target: pd.Series  # type: ignore[type-arg]
    feature_names: list[str]


class HousingDataLoader:
    """Loads the California Housing dataset into a HousingDataset."""

    def load(self) -> HousingDataset:
        bunch = fetch_california_housing()
        features = pd.DataFrame(bunch.data, columns=bunch.feature_names)
        target = pd.Series(bunch.target, name="MedHouseVal")
        return HousingDataset(
            features=features,
            target=target,
            feature_names=list(bunch.feature_names),
        )
