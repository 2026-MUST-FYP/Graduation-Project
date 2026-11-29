import unittest
import numpy as np
import torch
from yocsat.geometry import Camera
from yocsat.tracking import StereoTracker
from yocsat.offline import complete_records


class LinearCompletionFixture(torch.nn.Module):
    """Oracle-like linear interpolator for plumbing, not a learned accuracy test."""
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, xy, mask):
        out = torch.zeros_like(xy)
        for batch in range(len(xy)):
            indices = torch.where(mask[batch])[0].cpu().numpy()
            for axis in range(2):
                values = xy[batch, mask[batch], axis].detach().cpu().numpy()
                out[batch, :, axis] = torch.tensor(np.interp(np.arange(xy.shape[1]), indices, values))
        return out


class OfflineTests(unittest.TestCase):
    def fixture(self):
        k = np.array([[1000., 0, 960], [0, 1000, 540], [0, 0, 1]])
        left = Camera(k, np.eye(3), np.zeros(3), np.zeros(5), (1920, 1080))
        right = Camera(k, np.eye(3), np.array([-.8, 0, 0]), np.zeros(5), (1920, 1080))
        tracker = StereoTracker(left, right)
        records, truth = [], []
        for i in range(12):
            t = i*.01
            point = np.array([.1+t, .2+2*t, 6.])
            a, b = (None, None) if i in (4, 5) else (left.project(point), right.project(point))
            record = tracker.update(t, t, a, b)
            record.update(left_time_s=t, right_time_s=t, left_center_px=a, right_center_px=b)
            records.append(record)
            truth.append(point)
        return records, truth, left, right

    def test_stereo_gap_completion_preserves_measurements(self):
        records, truth, left, right = self.fixture()
        result = complete_records(records, left, right, LinearCompletionFixture().eval(), window=9, mode='convex_hypothesis')
        for i, row in enumerate(result):
            np.testing.assert_allclose(row['completed_world_m'], truth[i], atol=1e-5)
            self.assertEqual(row['completion_source'], 'convex_hypothesis' if i in (4, 5) else 'measured')
            if i in (4, 5):
                self.assertIsNone(row['measured_world_m'])

    def test_unsync_or_no_prior_not_fabricated(self):
        records, _, left, right = self.fixture()
        records[4]['left_time_s'] -= .005
        records[4]['right_time_s'] += .005
        records[5]['predicted_world_m'] = None
        result = complete_records(records, left, right, LinearCompletionFixture().eval(), window=9, mode='convex_hypothesis')
        for i in (4, 5):
            self.assertTrue(np.isnan(result[i]['completed_world_m']).all())
            self.assertEqual(result[i]['completion_source'], 'missing')


if __name__ == '__main__':
    unittest.main()
