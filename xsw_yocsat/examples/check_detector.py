"""CPU functional check at the paper's 640px crop size, not a speed benchmark."""
import json
from pathlib import Path
import time
import torch
from yocsat.detector import YOCSA


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    reports = []
    for variant in ("diagram_concat", "residual_c2f"):
        model = YOCSA(variant=variant).eval()
        start = time.perf_counter()
        with torch.no_grad():
            decoded, raw = model(torch.zeros(1, 3, 640, 640))
        report = {"variant": variant, "input": [1, 3, 640, 640],
                  "raw_shapes": [list(t.shape) for t in raw],
                  "decoded_shape": list(decoded.shape),
                  "finite": bool(torch.isfinite(decoded).all()),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "unwarmed_cpu_seconds": time.perf_counter()-start,
                  "trained": False, "accuracy_evaluated": False}
        reports.append(report)
    output = Path(__file__).resolve().parents[1] / 'validation'
    output.mkdir(exist_ok=True)
    (output / 'detector_640.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
