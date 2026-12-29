import random
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from psyke import Clustering, Extractor
from psyke.extraction.hypercubic import Grid
from psyke.genetic.gin import GIn
from psyke.utils import get_default_random_seed, set_default_random_seed, set_deterministic_mode
from psyke.utils.dataframe import get_discrete_dataset, get_discrete_features_supervised


class TestReproducibility(unittest.TestCase):
    def setUp(self):
        x = np.arange(20, dtype=float)
        self.data = pd.DataFrame({'x': x, 'y': (x > 10).astype(float)})
        self.oracle = DecisionTreeRegressor(random_state=7).fit(self.data[['x']], self.data.y)

    def test_extract_twice_without_consuming_global_rng(self):
        classifier = DecisionTreeClassifier(random_state=7).fit(self.data[['x']], np.where(self.data.y, 'one', 'zero'))
        state = np.random.get_state()
        for model in [Extractor.gridex(self.oracle, Grid(), min_examples=25),
                      Extractor.gridrex(self.oracle, Grid(), min_examples=25),
                      Extractor.hex(self.oracle, Grid(), min_examples=25),
                      Extractor.divine(classifier, k=2),
                      Extractor.cosmik(self.oracle, max_components=2, k=2),
                      Extractor.ginger(self.oracle, ['x'], [1.], 1, n_gen=1, n_pop=5),
                      Extractor.iter(self.oracle, min_examples=25, max_iterations=5),
                      Extractor.born_again(self.oracle, n_samples=25),
                      Extractor.creepy(self.oracle, Clustering.exact, depth=1, error_threshold=0.1),
                      Extractor.creepy(self.oracle, Clustering.cream, depth=1, error_threshold=0.1)]:
            with self.subTest(model=type(model).__name__):
                first = model.extract(self.data).to_immutable_theory()
                self.assertGreater(model.n_rules, 0)
                self.assertTrue(first.equals(model.extract(self.data), False))
                np.testing.assert_equal(state, np.random.get_state())

    def test_cart_numeric_class_ids(self):
        labels = (self.data.x % 2).astype(int)
        classifier = DecisionTreeClassifier(random_state=7).fit(self.data[['x']], labels)
        model = Extractor.cart(classifier, max_depth=1)
        model.extract(self.data)
        self.assertTrue(set(model.predict(self.data[['x']])).issubset({0, 1}))

    def test_seed_resolved_at_construction(self):
        self.addCleanup(set_default_random_seed, get_default_random_seed())
        self.addCleanup(set_deterministic_mode, True)
        set_default_random_seed(99)
        self.assertEqual(Extractor.cart(self.oracle).seed, 99)
        self.assertEqual(Extractor.iter(self.oracle).seed, 99)
        self.assertEqual(Extractor.gridex(self.oracle, Grid(), seed=0).seed, 0)
        set_deterministic_mode(False)
        for _ in range(10):
            self.assertIn(get_default_random_seed(), range(2 ** 32))

    def test_genetic_search_restores_random_state(self):
        search = GIn((self.data[['x']], self.data.y), None, ['x'], [1.], [1])
        state = random.getstate()
        first = search.run(n_pop=5, n_gen=1, seed=7)
        second = search.run(n_pop=5, n_gen=1, seed=7)
        self.assertEqual(first[:2], second[:2])
        self.assertEqual(random.getstate(), state)
        with patch.object(search.toolbox, 'population', side_effect=ValueError), self.assertRaises(ValueError):
            search.run()
        self.assertEqual(random.getstate(), state)

    def test_ginger_reuses_fitted_polynomial_features(self):
        model = Extractor.ginger(self.oracle, ['x'], [1.], 1, n_gen=1, n_pop=5)
        model.extract(self.data)
        with patch.object(model.trained_poly, 'fit', side_effect=AssertionError):
            prediction = model.predict(self.data[['x']])
            self.assertEqual(len(prediction), len(self.data))
            with self.assertRaises(ValueError):
                model.predict(self.data[['y']])

    def test_grid_fairness_is_local(self):
        grid = Grid()
        grid.make_fair(['x'])
        self.assertEqual(grid.get('x', 0), 1)
        self.assertEqual(Grid().get('x', 0), 2)

    def test_normalization_and_list_predictions(self):
        normalization = {'y': (10., 4.), 'x': (1., 1.)}
        model = Extractor.cart(self.oracle, normalization=normalization)
        model.extract(self.data)
        np.testing.assert_array_equal(model.predict(self.data[['x']]), self.data.y * 4 + 10)
        self.assertEqual(model.mae(self.data), 0)
        oracle = Mock()
        oracle.predict.return_value = [0.] * len(self.data)
        self.assertAlmostEqual(model.mae(self.data, predictor=oracle), self.data.y.mean() * 4)

    def test_preserve_duplicate_indices(self):
        frame = self.data.copy()
        frame.index = [1] * len(frame)
        model = Extractor.cart(self.oracle)
        pd.testing.assert_frame_equal(model._substitute_output(frame), frame)

    def test_constant_groups_and_singletons(self):
        data = pd.DataFrame({'x': [1., 1., 3.], 'label': ['a', 'a', 'b']})
        features = get_discrete_features_supervised(data)
        encoded = get_discrete_dataset(data[['x']], iter(features))
        pd.testing.assert_frame_equal(encoded, pd.DataFrame({'x_0': [1, 1, 0], 'x_1': [0, 0, 1]}))
