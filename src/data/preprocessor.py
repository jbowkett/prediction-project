import pandas as pd
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    """Scales features to zero mean and unit variance.

    Wraps sklearn's StandardScaler but preserves DataFrame column names
    and provides a typed interface.
    """

    def __init__(self) -> None:
        self._scaler: StandardScaler = StandardScaler()

    def fit(self, features: pd.DataFrame) -> None:
        self._scaler.fit(features)

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        scaled = self._scaler.transform(features)
        return pd.DataFrame(scaled, columns=features.columns, index=features.index)

    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        self.fit(features)
        return self.transform(features)
