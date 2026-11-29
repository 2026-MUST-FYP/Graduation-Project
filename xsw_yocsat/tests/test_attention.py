import unittest
import torch
from torch.autograd import gradcheck
from yocsat.attention import local_aggregation, ContextualTransformer, SpatialGroupEnhance


class AttentionTests(unittest.TestCase):
    def test_local_kernel_against_scalar_oracle(self):
        # Distinct channels catch contiguous-group vs modulo-group mistakes.
        torch.manual_seed(9)
        x = torch.randn(1, 8, 3, 4, dtype=torch.double)
        weights = torch.randn(1, 2, 9, 3, 4, dtype=torch.double)
        expected = torch.zeros_like(x)
        for c in range(8):
            for y in range(3):
                for z in range(4):
                    for ky in range(3):
                        for kx in range(3):
                            iy, ix = y + ky - 1, z + kx - 1
                            if 0 <= iy < 3 and 0 <= ix < 4:
                                expected[0, c, y, z] += x[0, c, iy, ix] * weights[0, c % 2, ky*3+kx, y, z]
        torch.testing.assert_close(local_aggregation(x, weights), expected)

    def test_local_gradients(self):
        x = torch.randn(1, 2, 2, 2, dtype=torch.double, requires_grad=True)
        w = torch.randn(1, 1, 9, 2, 2, dtype=torch.double, requires_grad=True)
        self.assertTrue(gradcheck(local_aggregation, (x, w), fast_mode=True))

    def test_cot_train_backward_and_eval(self):
        model = ContextualTransformer(16)
        x = torch.randn(2, 16, 7, 9, requires_grad=True)
        output = model(x)
        self.assertEqual(output.shape, x.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        model.eval()
        self.assertTrue(torch.isfinite(model(x[:1])).all())

    def test_sge_initial_gate_and_degenerate_spatial_size(self):
        model = SpatialGroupEnhance(4)
        for shape in [(2, 16, 5, 7), (1, 16, 1, 1)]:
            x = torch.randn(shape, requires_grad=True)
            torch.testing.assert_close(model(x), x * torch.sigmoid(torch.tensor(1.)))
            model(x).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaises(ValueError):
            model(torch.randn(1, 7, 2, 2))


if __name__ == '__main__':
    unittest.main()
