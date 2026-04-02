from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass(frozen=True)
class EvaluationReport:
    """Metrics from evaluating a model's predictions against actuals."""
    r_squared: float
    mae: float
    rmse: float
    residuals: pd.Series  # type: ignore[type-arg]


class ModelEvaluator:
    """Evaluates model predictions against actual values."""

    def evaluate(
        self,
        actuals: pd.Series,  # type: ignore[type-arg]
        predictions: pd.Series,  # type: ignore[type-arg]
    ) -> EvaluationReport:
        return EvaluationReport(
            r_squared=r2_score(actuals, predictions),
            mae=mean_absolute_error(actuals, predictions),
            rmse=np.sqrt(mean_squared_error(actuals, predictions)),
            residuals=actuals - predictions,
        )
