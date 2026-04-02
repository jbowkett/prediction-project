import numpy as np
import pandas as pd

from src.features.engineer import FeatureEngineer


class TestFeatureEngineer:
    def _make_features(self) -> pd.DataFrame:
        return pd.DataFrame({
            "MedInc": [3.0, 5.0],
            "HouseAge": [20.0, 30.0],
            "AveRooms": [6.0, 8.0],
            "AveBedrms": [2.0, 2.0],
            "Population": [1000.0, 500.0],
            "AveOccup": [3.0, 2.5],
            "Latitude": [34.0, 37.0],
            "Longitude": [-118.0, -122.0],
        })

    def test_adds_rooms_per_bedroom_column(self) -> None:
        features = self._make_features()
        engineer = FeatureEngineer()

        result = engineer.transform(features)

        assert "RoomsPerBedroom" in result.columns
        np.testing.assert_almost_equal(result["RoomsPerBedroom"].iloc[0], 3.0)
        np.testing.assert_almost_equal(result["RoomsPerBedroom"].iloc[1], 4.0)

    def test_adds_population_per_household_column(self) -> None:
        features = self._make_features()
        engineer = FeatureEngineer()

        result = engineer.transform(features)

        assert "PopulationPerHousehold" in result.columns
        np.testing.assert_almost_equal(result["PopulationPerHousehold"].iloc[0], 1000.0 / 3.0)
        np.testing.assert_almost_equal(result["PopulationPerHousehold"].iloc[1], 500.0 / 2.5)

    def test_adds_log_population_column(self) -> None:
        features = self._make_features()
        engineer = FeatureEngineer()

        result = engineer.transform(features)

        assert "LogPopulation" in result.columns
        np.testing.assert_almost_equal(
            result["LogPopulation"].iloc[0], np.log1p(1000.0),
        )

    def test_preserves_original_columns(self) -> None:
        features = self._make_features()
        original_cols = list(features.columns)
        engineer = FeatureEngineer()

        result = engineer.transform(features)

        for col in original_cols:
            assert col in result.columns

    def test_does_not_mutate_input_dataframe(self) -> None:
        features = self._make_features()
        original_cols = list(features.columns)
        engineer = FeatureEngineer()

        engineer.transform(features)

        assert list(features.columns) == original_cols

    def test_output_has_expected_column_count(self) -> None:
        features = self._make_features()
        engineer = FeatureEngineer()

        result = engineer.transform(features)

        # 8 original + 3 engineered
        assert result.shape[1] == 11
