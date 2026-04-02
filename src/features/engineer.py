import numpy as np
import pandas as pd


class FeatureEngineer:
    """Derives new features from the raw California Housing columns.

    Each engineered feature captures a relationship that the raw
    columns don't express directly — like computing a DTO field
    from multiple raw JSON properties.
    """

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        result = features.copy()
        result["RoomsPerBedroom"] = result["AveRooms"] / result["AveBedrms"]
        result["PopulationPerHousehold"] = result["Population"] / result["AveOccup"]
        result["LogPopulation"] = np.log1p(result["Population"])
        return result
