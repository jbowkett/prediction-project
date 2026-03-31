import pandas as pd

from src.data.loader import HousingDataset
from src.data.splitter import DataSplitter, SplitData


class TestDataSplitter:
    def _make_dataset(self, n_rows: int = 100) -> HousingDataset:
        feature_names = ["f1", "f2"]
        features = pd.DataFrame(
            {"f1": range(n_rows), "f2": range(n_rows, n_rows * 2)},
        )
        target = pd.Series(range(n_rows), name="target")
        return HousingDataset(
            features=features, target=target, feature_names=feature_names,
        )

    def test_splits_with_default_ratio(self) -> None:
        dataset = self._make_dataset(100)
        splitter = DataSplitter(test_size=0.2, random_state=42)

        split = splitter.split(dataset)

        assert split.x_train.shape[0] == 80
        assert split.x_test.shape[0] == 20
        assert split.y_train.shape[0] == 80
        assert split.y_test.shape[0] == 20

    def test_split_preserves_feature_columns(self) -> None:
        dataset = self._make_dataset(100)
        splitter = DataSplitter(test_size=0.2, random_state=42)

        split = splitter.split(dataset)

        assert list(split.x_train.columns) == ["f1", "f2"]
        assert list(split.x_test.columns) == ["f1", "f2"]

    def test_split_is_reproducible_with_same_seed(self) -> None:
        dataset = self._make_dataset(100)
        splitter = DataSplitter(test_size=0.2, random_state=42)

        split_a = splitter.split(dataset)
        split_b = splitter.split(dataset)

        pd.testing.assert_frame_equal(split_a.x_train, split_b.x_train)

    def test_train_and_test_have_no_overlapping_indices(self) -> None:
        dataset = self._make_dataset(100)
        splitter = DataSplitter(test_size=0.2, random_state=42)

        split = splitter.split(dataset)

        train_indices = set(split.x_train.index)
        test_indices = set(split.x_test.index)
        assert train_indices.isdisjoint(test_indices)
