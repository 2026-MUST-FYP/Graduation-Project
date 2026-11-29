import unittest
import numpy as np
import torch
from yocsat.pipeline import prepare_image, restore_boxes, StereoImagePipeline, ImageDetector
from yocsat.detector import YOCSA
from test_geometry_tracking import cameras


class PipelineTests(unittest.TestCase):
    def test_expired_roi_reset_before_detection(self):
        left, right = cameras()
        seen = []
        def detector(image, roi):
            seen.append(roi)
            return []
        pipeline = StereoImagePipeline(detector, left, right)
        pipeline.tracker.history.append((0., np.array([0., 0., 6.])))
        pipeline.tracker.rois = [(0, 0, 640, 640)]*2
        image = np.zeros((1080, 1920, 3), np.uint8)
        pipeline.update(image, image, 1., 1.)
        self.assertEqual(seen, [(640, 220, 1280, 860)]*2)
        self.assertEqual(len(pipeline.tracker.history), 0)

    def test_letterbox_rounding_crop_and_color(self):
        image = np.zeros((91, 137, 3), np.uint8)
        image[:] = [10, 20, 30]
        tensor, transform = prepare_image(image, (7, 9, 114, 80), size=96)
        self.assertEqual(tuple(tensor.shape), (1, 3, 96, 96))
        np.testing.assert_allclose(tensor[0, :, 48, 48], np.array([30, 20, 10])/255, atol=1e-7)
        original = np.array([[10., 15, 100, 70]])
        encoded = original.copy()
        for axis in range(2):
            encoded[:, axis::2] = ((encoded[:, axis::2]-transform['origin'][axis]) *
                                   transform['scale'][axis]+transform['padding'][axis])
        np.testing.assert_allclose(restore_boxes(encoded, transform), original)

    def test_image_to_tracker_with_known_detection_fixture(self):
        left, right = cameras()
        point = np.array([.1, .1, 7.])
        coordinates = iter([left.project(point), right.project(point)])
        def fixture_detector(image, roi):
            return [{'center': next(coordinates).tolist(), 'confidence': 1.}]
        pipeline = StereoImagePipeline(fixture_detector, left, right)
        image = np.zeros((1080, 1920, 3), np.uint8)
        out = pipeline.update(image, image, 0., 0.)
        np.testing.assert_allclose(out['measured_world_m'], point, atol=1e-6)
        self.assertIsNone(out['rejection'])

    def test_actual_detector_image_adapter_no_detection(self):
        torch.set_num_threads(2)
        detector = ImageDetector(YOCSA(), size=64, confidence=.99999)
        self.assertEqual(detector(np.zeros((80, 100, 3), np.uint8)), [])


if __name__ == '__main__':
    unittest.main()
