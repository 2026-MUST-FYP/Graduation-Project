import unittest
import numpy as np
import cv2
from yocsat.geometry import Camera, triangulate, crop_roi
from yocsat.tracking import StereoTracker, TrackerConfig


def cameras():
    k = np.array([[1200., 0, 960], [0, 1200, 540], [0, 0, 1]])
    r, _ = cv2.Rodrigues(np.array([0., .03, 0.]))
    distortion = np.array([.01, -.001, .0001, .0002, 0.])
    return (Camera(k, np.eye(3), np.zeros(3), distortion, (1920, 1080)),
            Camera(k, r, -r @ np.array([.8, 0, 0]), distortion, (1920, 1080)))


class StereoTests(unittest.TestCase):
    def test_individual_timestamps_cannot_run_backwards(self):
        tracker = StereoTracker(*cameras())
        tracker.update(1., 1.)
        with self.assertRaises(ValueError):
            tracker.update(.99, 1.03)  # Mean increases, but left camera runs backwards.
        self.assertEqual(tracker.last_time, 1.)

    def test_triangulate_distorted_rotated_cameras(self):
        left, right = cameras()
        for p in (np.array([.2, .5, 7.]), np.array([-1., -.3, 3.])):
            got, error = triangulate(left, right, left.project(p), right.project(p))
            np.testing.assert_allclose(got, p, atol=1e-7)
            self.assertLess(error, 1e-6)
        with self.assertRaises(ValueError):
            triangulate(left, left, [960, 540], [960, 540])
        with self.assertRaises(ValueError):
            triangulate(left, right, left.project(p), right.project(p) + [0, 100])

    def test_roi_boundaries(self):
        self.assertEqual(crop_roi([-10, 9999], (1920, 1080)), (0, 440, 640, 1080))
        self.assertEqual(crop_roi([100, 100], (320, 240)), (0, 0, 320, 240))

    def test_causal_prediction_missing_sync_and_recovery(self):
        left, right = cameras()
        tracker = StereoTracker(left, right, TrackerConfig(roi_interval=2))
        origin = 1_700_000_000.
        def truth(dt):
            return np.array([.1 + dt, -.2 + dt - 4.9*dt*dt, 6 + 2*dt])
        for i in range(5):
            t = origin + i*.01
            p = truth(t-origin)
            result = tracker.update(t, t, left.project(p), right.project(p))
            np.testing.assert_allclose(result['measured_world_m'], p, atol=1e-6)
        t = origin + .05
        missing = tracker.update(t, t)
        self.assertIsNone(missing['measured_world_m'])
        np.testing.assert_allclose(missing['predicted_world_m'], truth(t-origin), atol=1e-6)
        self.assertEqual(len(tracker.history), 5)
        unsync = tracker.update(origin+.06, origin+.07, [10, 10], [10, 10])
        self.assertEqual(unsync['rejection'], 'unsynchronized')
        p = np.array([2., 1., 5.])
        recovered = tracker.update(origin+1, origin+1, left.project(p), right.project(p))
        np.testing.assert_allclose(recovered['measured_world_m'], p, atol=1e-6)
        self.assertEqual(len(tracker.history), 1)
        with self.assertRaises(ValueError):
            tracker.update(origin+1, origin+1)


if __name__ == '__main__':
    unittest.main()
