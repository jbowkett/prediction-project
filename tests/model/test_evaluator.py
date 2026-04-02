import numpy as np
import pandas as pd

from src.model.evaluator import ModelEvaluator, EvaluationReport


class TestModelEvaluator:
    def test_perfect_predictions_give_r_squared_of_one(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        predictions = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        evaluator = ModelEvaluator()

        report = evaluator.evaluate(actuals, predictions)

        np.testing.assert_almost_equal(report.r_squared, 1.0)

    def test_perfect_predictions_give_zero_mae(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0])
        predictions = pd.Series([1.0, 2.0, 3.0])
        evaluator = ModelEvaluator()

        report = evaluator.evaluate(actuals, predictions)

        np.testing.assert_almost_equal(report.mae, 0.0)

    def test_perfect_predictions_give_zero_rmse(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0])
        predictions = pd.Series([1.0, 2.0, 3.0])
        evaluator = ModelEvaluator()

        report = evaluator.evaluate(actuals, predictions)

        np.testing.assert_almost_equal(report.rmse, 0.0)

    def test_mae_is_average_absolute_error(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0])
        predictions = pd.Series([1.5, 2.5, 3.5])
        evaluator = ModelEvaluator()

        report = evaluator.evaluate(actuals, predictions)

        np.testing.assert_almost_equal(report.mae, 0.5)

    def test_rmse_penalises_large_errors(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0])
        # One prediction is way off
        predictions_small_errors = pd.Series([1.1, 2.1, 3.1])
        predictions_one_big_error = pd.Series([1.0, 2.0, 3.3])
        evaluator = ModelEvaluator()

        report_small = evaluator.evaluate(actuals, predictions_small_errors)
        report_big = evaluator.evaluate(actuals, predictions_one_big_error)

        # Same MAE (0.1 vs 0.1), but RMSE is higher for the big error case
        assert report_big.rmse > report_small.rmse

    def test_report_has_residuals(self) -> None:
        actuals = pd.Series([1.0, 2.0, 3.0])
        predictions = pd.Series([1.5, 1.8, 3.2])
        evaluator = ModelEvaluator()

        report = evaluator.evaluate(actuals, predictions)

        expected_residuals = actuals - predictions
        pd.testing.assert_series_equal(report.residuals, expected_residuals)
