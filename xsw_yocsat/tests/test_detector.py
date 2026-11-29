import tempfile
import unittest
from pathlib import Path
import torch
from yocsat.detector import YOCSA


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_shapes_loss_backward_roundtrip(self):
        torch.manual_seed(3)
        model = YOCSA()
        batch = {"img": torch.rand(2, 3, 64, 64), "batch_idx": torch.tensor([0, 1]),
                 "cls": torch.zeros(2, 1),
                 "bboxes": torch.tensor([[.5, .5, .2, .2], [.3, .6, .15, .15]])}
        model.train()
        raw = model(batch["img"])
        self.assertEqual([tuple(t.shape) for t in raw],
                         [(2, 65, 8, 8), (2, 65, 4, 4), (2, 65, 2, 2)])
        loss, components = model.loss(batch, raw)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        model.eval()
        with torch.no_grad():
            expected = model(batch["img"])[0]
        self.assertEqual(tuple(expected.shape), (2, 5, 84))
        temp_root = Path(__file__).resolve().parents[1] / '.tmp'
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as td:
            file = Path(td) / "model.pt"
            model.save_weights(file)
            recovered = YOCSA.load_weights(file).eval()
            with torch.no_grad():
                torch.testing.assert_close(recovered(batch["img"])[0], expected)

    def test_alternative_structure_and_rectangular_input(self):
        model = YOCSA(variant="residual_c2f").eval()
        with torch.no_grad():
            result = model(torch.zeros(1, 3, 64, 96))[0]
        self.assertEqual(tuple(result.shape), (1, 5, 126))
        self.assertTrue(torch.isfinite(result).all())


if __name__ == '__main__':
    unittest.main()
