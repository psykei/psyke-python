import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from psyke import Extractor
from psyke.extraction.born_again import _sample
from test.unit import get_substitutions


class TestBornAgain(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({'a': [0, 0, 1, 1], 'b': [0, 1, 0, 1], 'result': ['ignored'] * 4})
        self.features = self.data.iloc[:, :-1]

    def assert_theory_matches(self, extractor, data):
        cast, queries = get_substitutions(data, extractor.theory)
        self.assertTrue(all(query.is_yes for query in queries))
        expected = [cast(query.solved_query.get_arg_at(data.shape[1] - 1)) for query in queries]
        np.testing.assert_array_equal(expected, extractor.predict(data.iloc[:, :-1]))

    def test_extract_classification(self):
        oracle = Mock(spec=['predict'])
        oracle.predict.side_effect = lambda x: np.where(x.a == x.b, 'same', 'different')
        model = Extractor.born_again(oracle, max_depth=2, seed=7, n_samples=128)
        first = model.extract(self.data)
        self.assertEqual(model.n_rules, 4)
        self.assertEqual(oracle.predict.call_count, 7)
        self.assertTrue(all(len(call.args[0]) == 128 for call in oracle.predict.call_args_list))
        self.assertTrue(first.to_immutable_theory().equals(model.extract(self.data), False))
        oracle.predict.reset_mock()
        np.testing.assert_array_equal(model.predict(self.features), ['same', 'different', 'different', 'same'])
        self.assert_theory_matches(model, self.data)
        self.assertEqual(model.predict_why({'a': 0, 'b': 1}, verbose=False)[0], 'different')
        oracle.predict.assert_not_called()

    def test_regression_and_boundary(self):
        oracle = Mock(spec=['predict'])
        oracle.predict.side_effect = lambda x: (x.a.to_numpy() * 2.5).reshape(-1, 1)
        model = Extractor.born_again(oracle, max_depth=1, seed=0, n_samples=64)
        model.extract(self.data)
        data = pd.DataFrame({'a': [0.5, 0.50001], 'b': [1, 0], 'result': [0., 2.5]})
        self.assertEqual(model.n_rules, 2)
        self.assertEqual(model.mae(data), 0)
        self.assert_theory_matches(model, data)

    def test_numeric_classification(self):
        oracle = Mock(spec=['predict'])
        oracle.predict.side_effect = lambda x: x.a
        model = Extractor.born_again(oracle, max_depth=0, task=Extractor.Task.CLASSIFICATION, n_samples=128)
        model.extract(self.data)
        self.assertEqual(model.n_rules, 1)
        self.assertIn(model.predict(self.features)[0], (0, 1))

    def test_keep_only_supported_splits(self):
        # Both columns agree on all original examples. A synthetic XOR split in either child
        # would give a grandchild without any original support.
        oracle = Mock(spec=['predict'])
        oracle.predict.side_effect = lambda x: np.where(x.a == x.b, 'same', 'different')
        model = Extractor.born_again(oracle, max_depth=3, seed=7, smearing=1., n_samples=256)
        model.extract(self.data.iloc[[0, 3]])
        self.assertEqual(model.n_rules, 2)
        self.assert_theory_matches(model, self.data)

    def test_conditional_sampling(self):
        features = self.features.iloc[[0, 3]]
        allowed = np.array([[True, True], [False, True]])
        rng = np.random.default_rng(42)
        for smearing, expected in [(0., 0.), (0.5, 0.375), (1., 0.5)]:
            with self.subTest(smearing=smearing):
                sample = _sample(features, allowed, 10000, smearing, rng)
                self.assertTrue((sample.a == 0).all())
                self.assertAlmostEqual(sample.b.mean(), expected, delta=0.02)

    def test_invalid_parameters(self):
        for params in [dict(max_depth=-1), dict(n_samples=0), dict(smearing=1.1), dict(task='unknown')]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                Extractor.born_again(None, **params)

    def test_invalid_data(self):
        oracle = Mock(spec=['predict'])
        model = Extractor.born_again(oracle)
        with self.assertRaises(RuntimeError):
            model.predict(self.features)
        with self.assertRaises(ValueError):
            model.extract(self.data.assign(a=np.nan))
        oracle.predict.return_value = np.ones((len(self.data), 2))
        with self.assertRaises(ValueError):
            model.extract(self.data)
