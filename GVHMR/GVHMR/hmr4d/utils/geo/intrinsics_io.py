"""Load explicit full-scene pinhole intrinsics and record their provenance."""
import json
from pathlib import Path
import torch


def load_intrinsics(path, width, height):
    info = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    K = torch.tensor(info["K"], dtype=torch.float32)
    size = info["image_size"]
    if K.shape != (3, 3) or not torch.isfinite(K).all():
        raise ValueError("K must be a finite 3x3 matrix")
    if not torch.allclose(K[2], torch.tensor([0., 0., 1.])):
        raise ValueError("Expected pinhole K last row [0,0,1]")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[1, 0]) > 1e-6:
        raise ValueError("Expected upper-triangular pinhole K with positive fx/fy")
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("image_size must be [width,height]")
    if not info.get("source") or info.get("calibration_status") not in ("measured", "estimated"):
        raise ValueError("Declare source and calibration_status: measured or estimated")
    software_assumption = info["calibration_status"] == "estimated" and info.get("distortion_assumption") == "zero_for_software_test"
    if not info.get("image_is_undistorted", False) and not software_assumption:
        raise ValueError("Use an undistorted/pinhole video and the K for that image domain")
    if any(abs(float(v)) > 1e-12 for v in info.get("distortion", [])):
        raise ValueError("This interface expects zero residual distortion for the supplied video")
    if [width, height] != size and not info.get("allow_resize", False):
        raise ValueError("Resolution differs: confirm a pure full-frame resize with allow_resize=true")
    A = torch.diag(torch.tensor([width / size[0], height / size[1], 1.]))
    K_scaled = A @ K
    metadata = dict(info, K_input=K.tolist(), K_fullimg=K_scaled.tolist(),
                    actual_image_size=[width, height], resize_transform=A.tolist(),
                    calibrated_experiment=info["calibration_status"] == "measured",
                    note="The learned head retains original BEDLAM scalar box/fx conditioning; arbitrary focal anisotropy has not been retrained or empirically validated.")
    return K_scaled, metadata
