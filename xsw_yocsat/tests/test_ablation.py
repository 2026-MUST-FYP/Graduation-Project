import unittest
import torch
from ultralytics.nn.tasks import DetectionModel
from yocsat.detector import YOCSA, CoT2f, C2fSGE, SGEDetect


class AblationTests(unittest.TestCase):
    def test_baseline_is_exact_upstream_model(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        original = DetectionModel('yolov8s.yaml', nc=1, verbose=False).eval()
        torch.manual_seed(42)
        baseline = YOCSA(ablation='baseline').eval()
        self.assertEqual(set(original.state_dict()), set(baseline.state_dict()))
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, baseline.state_dict()[key]), key)
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            self.assertTrue(torch.equal(original(x)[0], baseline(x)[0]))

    def test_ablation_module_boundaries(self):
        torch.set_num_threads(2)
        for mode in ('cot', 'sge', 'full'):
            model = YOCSA(ablation=mode).eval()
            self.assertEqual(isinstance(model.model[2], CoT2f), mode in ('cot', 'full'))
            self.assertEqual(isinstance(model.model[12], C2fSGE), mode in ('sge', 'full'))
            self.assertEqual(isinstance(model.model[-1], SGEDetect), mode in ('sge', 'full'))
            with torch.no_grad():
                self.assertTrue(torch.isfinite(model(torch.rand(1, 3, 64, 64))[0]).all())


if __name__ == '__main__':
    unittest.main()
