from src.data.loader import HousingDataLoader, HousingDataset


class TestHousingDataLoader:
    def test_loads_dataset_with_expected_shape(self) -> None:
        loader = HousingDataLoader()
        dataset = loader.load()

        assert dataset.features.shape[0] == 20_640
        assert dataset.features.shape[1] == 8
        assert dataset.target.shape[0] == 20_640

    def test_loads_dataset_with_expected_feature_names(self) -> None:
        loader = HousingDataLoader()
        dataset = loader.load()

        assert list(dataset.feature_names) == [
            "MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude",
        ]

    def test_dataset_contains_no_nulls(self) -> None:
        loader = HousingDataLoader()
        dataset = loader.load()

        assert not dataset.features.isnull().any().any()
        assert not dataset.target.isnull().any()
