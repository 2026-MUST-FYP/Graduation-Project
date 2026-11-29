import unittest
from yocsat.video import MonocularROI


class VideoROITests(unittest.TestCase):
    def test_causal_prediction_and_recovery(self):
        tracker = MonocularROI((1280, 720), size=200, refresh=1, reacquire=30)
        self.assertIsNone(tracker.before(0))
        tracker.after(0, [400, 300])
        self.assertEqual(tracker.before(1), (300, 200, 500, 400))
        tracker.after(1, [410, 300])
        self.assertEqual(tracker.before(2), (320, 200, 520, 400))
        tracker.after(2, None)
        self.assertIsNone(tracker.before(3))
        tracker.after(3, [500, 300])
        self.assertIsNone(tracker.before(30))
        with self.assertRaises(ValueError):
            tracker.before(30)


if __name__ == '__main__':
    unittest.main()
