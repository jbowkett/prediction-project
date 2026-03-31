from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import HousingDataset


@dataclass(frozen=True)
class SplitData:
    """Train/test split — the four pieces you always need."""
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series  # type: ignore[type-arg]
    y_test: pd.Series  # type: ignore[type-arg]


class DataSplitter:
    """Splits a HousingDataset into train and test sets."""

    def __init__(self, test_size: float = 0.2, random_state: int = 42) -> None:
        self._test_size = test_size
        self._random_state = random_state

    def split(self, dataset: HousingDataset) -> SplitData:
        x_train, x_test, y_train, y_test = train_test_split(
            dataset.features,
            dataset.target,
            test_size=self._test_size,
            random_state=self._random_state,
        )
        return SplitData(
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
        )
