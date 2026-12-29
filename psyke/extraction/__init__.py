from abc import ABC

import numpy as np
import pandas as pd
from tuprolog.theory import Theory

from psyke import Extractor


def _predict_single_output(predictor, features: pd.DataFrame) -> np.ndarray:
    predictions = np.asarray(predictor.predict(features))
    if predictions.shape not in ((len(features),), (len(features), 1)):
        raise ValueError('Expected one prediction per example')
    return predictions.ravel()


class PedagogicalExtractor(Extractor, ABC):

    def __init__(self, predictor, discretization=None, normalization=None):
        Extractor.__init__(self, predictor=predictor, discretization=discretization, normalization=normalization)

    def _substitute_output(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        features = dataframe.iloc[:, :-1]
        # Assign positionally. An index join multiplies rows for duplicate indices.
        data = features.copy()
        data[dataframe.columns[-1]] = _predict_single_output(self.predictor, features)
        return data

    def extract(self, dataframe: pd.DataFrame) -> Theory:
        self._target_name = dataframe.columns[-1]
        self.theory = self._extract(self._substitute_output(dataframe))
        return self.theory

    def _extract(self, dataframe: pd.DataFrame) -> Theory:
        raise NotImplementedError('extract')
