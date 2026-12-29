"""Depth-limited Born Again Trees (Breiman and Shang, 1996)."""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from tuprolog.core import clause
from tuprolog.theory import Theory, mutable_theory

from psyke import Extractor
from psyke.extraction import _predict_single_output
from psyke.schema import GreaterThan, LessThan
from psyke.utils import get_default_random_seed
from psyke.utils.logic import PRECISION, create_head, create_term, create_variable_list


def _sample(features: pd.DataFrame, allowed: np.ndarray, size: int, smearing: float,
            rng: np.random.Generator) -> pd.DataFrame:
    """Draw smeared rows conditional on the path, without rejection sampling.

    allowed[i, j] tells whether original value (i, j) passes every path test on j.
    Given anchor i, a coordinate passes by keeping a valid value or replacing it
    with one of the valid donors. Multiply these probabilities to weight anchors.
    """
    if smearing == 0:
        rows = rng.choice(np.flatnonzero(allowed.all(axis=1)), size=size)
        return features.iloc[rows].reset_index(drop=True)

    replace_mass = smearing * allowed.mean(axis=0)
    passing = (1 - smearing) * allowed + replace_mass
    log_weights = np.log(passing).sum(axis=1)
    weights = np.exp(log_weights - log_weights.max())
    anchors = rng.choice(len(features), size=size, p=weights / weights.sum())
    replace = rng.random((size, features.shape[1])) < replace_mass / passing[anchors]
    columns = {}
    for j, name in enumerate(features):
        donors = rng.choice(np.flatnonzero(allowed[:, j]), size=size)
        rows = np.where(replace[:, j], donors, anchors)
        columns[name] = features[name].array.take(rows)
    return pd.DataFrame(columns)


class BornAgain(Extractor):
    """Distil a predictor using fresh, conditionally smeared examples at each node."""

    def __init__(self, predictor, max_depth: int = 3, n_samples: int | None = None,
                 smearing: float = 0.5, seed: int | None = None, task: Extractor.Task | None = None):
        super().__init__(predictor)
        if not isinstance(max_depth, int) or max_depth < 0:
            raise ValueError('max_depth must be a non-negative integer')
        if n_samples is not None and (not isinstance(n_samples, int) or n_samples < 1):
            raise ValueError('n_samples must be a positive integer')
        if not 0 <= smearing <= 1:
            raise ValueError('smearing must be between 0 and 1')
        if task not in (None, self.Task.CLASSIFICATION, self.Task.REGRESSION):
            raise ValueError('task must be classification or regression')
        self.max_depth = max_depth
        self.n_samples = n_samples
        self.smearing = smearing
        self.seed = get_default_random_seed() if seed is None else seed
        self.task = task
        self._rules = []

    @property
    def n_rules(self) -> int:
        return len(self._rules)

    def extract(self, dataframe: pd.DataFrame) -> Theory:
        if dataframe.empty or dataframe.shape[1] < 2:
            raise ValueError('Provide at least one row, one feature and a target column')
        if not dataframe.columns.is_unique or not all(isinstance(k, str) and k for k in dataframe):
            raise ValueError('Expected unique non-empty string column names')
        features = dataframe.iloc[:, :-1]
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
            raise ValueError('Features must be numeric')
        if not np.isfinite(features.to_numpy(dtype=float)).all():
            raise ValueError('Features must be finite')
        rng = np.random.default_rng(self.seed)
        rules = []
        theory = mutable_theory()

        def grow(allowed, path):
            sample = _sample(features, allowed, self.n_samples or len(features), self.smearing, rng)
            labels = _predict_single_output(self.predictor, sample)
            classification = self.task == self.Task.CLASSIFICATION if self.task is not None else (
                hasattr(self.predictor, 'classes_') or isinstance(labels[0], str)
            )
            support = allowed.all(axis=1)
            if len(path) < self.max_depth and support.sum() > 1:
                tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
                stump = tree(max_depth=1, random_state=int(rng.integers(2**31))).fit(sample, labels)
                if stump.get_n_leaves() == 2:
                    j = stump.tree_.feature[0]
                    name = features.columns[j]
                    threshold = round(float(stump.tree_.threshold[0]), PRECISION)
                    left = features[name].to_numpy(dtype=float) <= threshold
                    # Keep a split only if both children contain original examples.
                    if (left & support).any() and (~left & support).any():
                        for mask, condition in [(left, LessThan(threshold)), (~left, GreaterThan(threshold))]:
                            child = allowed.copy()
                            child[:, j] &= mask
                            grow(child, path + [(name, condition)])
                        return

            if classification:
                classes, counts = np.unique(labels, return_counts=True)
                prediction = classes[counts.argmax()]
            else:
                prediction = round(float(labels.mean()), PRECISION)
            variables = create_variable_list([], dataframe)
            head = create_head(dataframe.columns[-1], list(variables.values()), prediction)
            theory.assertZ(clause(head, [create_term(variables[k], test) for k, test in path]))
            rules.append((path, prediction))

        grow(np.ones(features.shape, dtype=bool), [])
        self._rules = rules
        self.theory = theory
        return theory

    def predict_why(self, data: dict[str, float], verbose: bool = True):
        for path, prediction in self._rules:
            if all(test.is_in(data[name]) for name, test in path):
                conditions = {}
                for name, test in path:
                    conditions.setdefault(name, []).append(test)
                if verbose:
                    print(f'{prediction} if {conditions}')
                return prediction, conditions
        if not self._rules:
            raise RuntimeError('Call extract before prediction')
        raise ValueError('Expected finite feature values')

    def _predict(self, dataframe: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict_why(row, verbose=False)[0] for row in dataframe.to_dict('records')])
