from parameterized import parameterized_class
from test.unit import initialize
import unittest


@parameterized_class(initialize('gridex'))
class TestGridEx(unittest.TestCase):

    def test_repeatable_extraction(self):
        first = self.extracted_theory.to_immutable_theory()
        self.assertGreater(self.extractor.n_rules, 0)
        self.assertTrue(first.equals(self.extractor.extract(self.training_set), False))

    def test_predict(self):
        if isinstance(self.extracted_test_y_from_theory[0], str):
            self.assertTrue(all(self.extracted_test_y_from_theory == self.extracted_test_y_from_extractor))
        else:
            # TODO: check this!
            self.assertTrue(max(abs(self.extracted_test_y_from_theory - self.extracted_test_y_from_extractor)) < 0.05)


if __name__ == '__main__':
    unittest.main()
