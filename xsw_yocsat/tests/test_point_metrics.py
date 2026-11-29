import unittest
import numpy as np
from yocsat.evaluate_points import evaluate


class PointMetricTests(unittest.TestCase):
    def test_counts_include_wrong_and_missed_positions(self):
        point = np.array([10., 10.])
        truth = {0: point, 1: point, 2: point, 3: None, 4: None}
        predictions = {0: point+[3, 4], 1: point+[10, 0], 2: None, 3: point, 4: None}
        report = evaluate(truth, predictions, 5)
        self.assertEqual([report[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 2, 2, 1])
        self.assertAlmostEqual(report['f1'], 1/3)
        self.assertEqual(report['mean_error_when_both_visible_px'], 7.5)

    def test_incomplete_predictions_rejected(self):
        with self.assertRaises(ValueError):
            evaluate({0: None}, {})
        report = evaluate({0: None}, {0: None})
        self.assertIsNone(report['recall'])
        self.assertIsNone(report['mean_error_when_both_visible_px'])


if __name__ == '__main__':
    unittest.main()
