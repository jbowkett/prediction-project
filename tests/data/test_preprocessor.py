import numpy as np
import pandas as pd

from src.data.preprocessor import Preprocessor


class TestPreprocessor:
    def test_scales_features_to_zero_mean(self) -> None:
        train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
        preprocessor = Preprocessor()

        preprocessor.fit(train)
        transformed = preprocessor.transform(train)

        # After standard scaling, mean should be ~0
        assert abs(transformed["a"].mean()) < 1e-10
        assert abs(transformed["b"].mean()) < 1e-10

    def test_scales_features_to_unit_variance(self) -> None:
        train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        preprocessor = Preprocessor()

        preprocessor.fit(train)
        transformed = preprocessor.transform(train)

        # Standard deviation should be ~1 (ddof=0 for population std)
        np.testing.assert_almost_equal(transformed["a"].std(ddof=0), 1.0, decimal=5)

    def test_transform_uses_training_statistics(self) -> None:
        train = pd.DataFrame({"a": [0.0, 10.0]})
        test = pd.DataFrame({"a": [5.0]})
        preprocessor = Preprocessor()

        preprocessor.fit(train)
        transformed = preprocessor.transform(test)

        # train mean=5, std=5, so test value 5 -> (5-5)/5 = 0
        np.testing.assert_almost_equal(transformed["a"].iloc[0], 0.0, decimal=5)

    def test_preserves_column_names(self) -> None:
        train = pd.DataFrame({"MedInc": [1.0, 2.0], "HouseAge": [3.0, 4.0]})
        preprocessor = Preprocessor()

        preprocessor.fit(train)
        transformed = preprocessor.transform(train)

        assert list(transformed.columns) == ["MedInc", "HouseAge"]

    def test_fit_transform_combines_both_steps(self) -> None:
        train = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        preprocessor = Preprocessor()

        combined = preprocessor.fit_transform(train)
        separate = preprocessor.transform(train)

        pd.testing.assert_frame_equal(combined, separate)
