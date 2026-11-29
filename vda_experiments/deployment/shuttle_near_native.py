"""One-shot near-native VDA inference on the existing 187..218 RGB cache.

Uses the official Metric Small inference method unchanged. A status marker is
created before GPU work so an OOM cannot trigger an accidental second attempt.
"""

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/shuttle_diagnostic_20261016/selected32_inputs_baseline.npz"
OUT = ROOT / "outputs/shuttle_near_native_20261020"
SIZE = 714
NETWORK_WIDTH = 1274
NETWORK_HEIGHT = 714


def save_status(path, report):
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status_path = OUT / "inference_status.json"
    if status_path.exists():
        raise RuntimeError(f"Attempt already recorded; refusing rerun: {status_path}")

    sys.path.insert(0, str(ROOT / "Video-Depth-Anything"))
    import torch
    from video_depth_anything.video_depth import VideoDepthAnything
    from video_depth_anything.util.transform import Resize

    with np.load(SOURCE, allow_pickle=False) as source:
        rgb = source["rgb"]
        frame_indices = source["frame_indices"]
        xy = source["xy"]
        fps = float(source["fps"])
    assert rgb.shape == (32, 720, 1280, 3)
    assert np.array_equal(frame_indices, np.arange(187, 219))
    assert xy.shape == (32, 2)
    assert fps == 30.0

    actual_size = Resize(
        SIZE, SIZE, keep_aspect_ratio=True, ensure_multiple_of=14,
        resize_method="lower_bound"
    ).get_size(1280, 720)
    assert actual_size == (NETWORK_WIDTH, NETWORK_HEIGHT)

    report = {
        "status": "started",
        "attempt": 1,
        "source_cache": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "source_frames": frame_indices.tolist(),
        "source_shape": list(rgb.shape),
        "source_fps": fps,
        "input_size": SIZE,
        "actual_network_input_wh": [int(v) for v in actual_size],
        "encoder": "vits",
        "checkpoint": "metric_video_depth_anything_vits.pth",
        "precision": "FP32",
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "temporal_context": "isolated 32-frame clip, same RGB cache as 392_clip and 518_clip",
        "core_model_modified": False,
    }
    save_status(status_path, report)

    torch.set_num_threads(4)
    try:
        model = VideoDepthAnything(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=True
        )
        checkpoint = ROOT / "Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
        model = model.cuda().eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        depths, output_fps = model.infer_video_depth(
            rgb, fps, input_size=SIZE, device="cuda", fp32=True
        )
        torch.cuda.synchronize()
        report["inference_seconds"] = time.perf_counter() - started
        report["output_shape"] = list(depths.shape)
        report["output_fps"] = output_fps
        report["finite"] = bool(np.isfinite(depths).all())
        report["nonnegative"] = bool((depths >= 0).all())
        if not report["finite"] or not report["nonnegative"]:
            raise RuntimeError("Depth output contains non-finite or negative values")
        assert depths.shape == (32, 720, 1280)
        np.savez_compressed(
            OUT / "depths_714_clip32.npz",
            depths=depths,
            frame_indices=frame_indices,
            xy=xy,
            fps=output_fps,
        )
        report["status"] = "success"
    except Exception as error:
        report["status"] = (
            "oom_stopped_no_retry"
            if isinstance(error, torch.cuda.OutOfMemoryError)
            or "out of memory" in str(error).lower()
            else "failed_stopped_no_retry"
        )
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        save_status(status_path, report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
