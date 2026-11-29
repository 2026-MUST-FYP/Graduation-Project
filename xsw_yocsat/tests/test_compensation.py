import unittest
import numpy as np
import torch
from yocsat.compensation import TrajectoryUNet, masked_loss, spline_complete, fuse_completed, complete_view


class CompensationTests(unittest.TestCase):
    def test_view_restores_scale_and_preserves_measurements(self):
        class ConstantModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(.5))
            def forward(self, xy, mask):
                return torch.ones_like(xy) * self.value
        model = ConstantModel().eval()
        xy = np.array([[np.nan, np.nan], [20., 30], [np.nan, np.nan], [80., 40], [np.nan, np.nan]])
        mask = np.array([False, True, False, True, False])
        output = complete_view(model, xy, mask, (200, 100))
        np.testing.assert_array_equal(output[mask], xy[mask])
        np.testing.assert_array_equal(output[2], [100, 50])
        self.assertTrue(np.isnan(output[[0, 4]]).all())
        model.train()
        with self.assertRaises(ValueError):
            complete_view(model, xy, mask, (200, 100))

    def test_odd_length_nan_mask_and_gradients(self):
        torch.manual_seed(7)
        model = TrajectoryUNet(width=8)
        truth = torch.rand(2, 17, 2)
        observed = torch.ones(2, 17, dtype=torch.bool)
        observed[:, 6:9] = False
        xy = truth.clone()
        xy[~observed] = float('nan')
        prediction = model(xy, observed)
        self.assertEqual(prediction.shape, truth.shape)
        loss = masked_loss(prediction, truth, ~observed)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        changed = xy.clone()
        changed[~observed] = 9999
        torch.testing.assert_close(model(changed, observed), prediction)
        with self.assertRaises(ValueError):
            masked_loss(prediction, truth, torch.zeros_like(observed))

    def test_spline_no_edge_or_long_gap_fabrication(self):
        t = np.arange(12)*.01
        xyz = np.column_stack((2*t, 3*t, 5 + t))
        mask = np.ones(12, dtype=bool)
        mask[[0, 3, 6, 7, 8, 11]] = False
        data = xyz.copy()
        data[~mask] = np.nan
        out = spline_complete(t, data, mask, max_gap_s=.025)
        np.testing.assert_allclose(out[3], xyz[3])
        self.assertTrue(np.isnan(out[[0, 6, 7, 8, 11]]).all())
        np.testing.assert_array_equal(out[mask], data[mask])

    def test_fusion_literal_is_not_silently_corrected(self):
        data = np.array([[1., 2, 3], [np.nan]*3, [np.nan]*3])
        mask = np.array([True, False, False])
        net = np.array([[20., 20, 20], [2., 4, 6], [8., 9, 10]])
        spline = net.copy()
        prior = net.copy()
        prior[2] += 100
        literal, labels = fuse_completed(data, mask, net, spline, prior, mode='paper_literal')
        np.testing.assert_array_equal(literal[0], data[0])
        np.testing.assert_array_equal(literal[1], [0, 0, 0])
        self.assertTrue(np.isnan(literal[2]).all())
        self.assertEqual(list(labels), ['measured', 'paper_literal', 'missing'])
        convex, _ = fuse_completed(data, mask, net, spline, prior, mode='convex_hypothesis')
        np.testing.assert_array_equal(convex[1], net[1])


if __name__ == '__main__':
    unittest.main()
