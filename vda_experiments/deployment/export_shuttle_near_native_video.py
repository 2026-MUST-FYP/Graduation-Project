"""Export labeled side-by-side videos from saved 714 depths; no inference."""

import json
from pathlib import Path

import cv2
import imageio
import numpy as np
from matplotlib import cm


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/shuttle_diagnostic_20261016"
OUT = ROOT / "outputs/shuttle_near_native_20261020"
TITLE = "VDA METRIC SMALL | NEAR-NATIVE 714 TEST | ONLY FRAMES 187-218 | NOT 392 FULL VIDEO"
NAME = "real_rally_001_f187-218_RGB_vs_VDA_MetricSmall_input714_1274x714_FP32"
DEPTH_LO, DEPTH_HI = 2.0, 20.0


def draw_text(image, value, location, scale=0.72):
    cv2.putText(image, value, location, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, value, location, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def frame_image(rgb, depth, source_frame, palette):
    h, w = rgb.shape[:2]
    assert (h, w) == (720, 1280)
    idx = np.rint(np.clip((depth - DEPTH_LO) / (DEPTH_HI - DEPTH_LO), 0, 1) * 255).astype(np.uint8)
    depth_rgb = palette[idx]
    canvas = np.empty((h + 54, w * 2, 3), dtype=np.uint8)
    canvas[:54] = (36, 36, 36)
    canvas[54:, :w] = rgb
    canvas[54:, w:] = depth_rgb
    draw_text(canvas, TITLE, (16, 36), scale=0.8)
    draw_text(canvas, f"ORIGINAL RGB | source frame {source_frame} | {source_frame/30:.3f} s", (14, 90))
    draw_text(canvas, "VDA 714 | predicted depth | fixed display scale 2-20 m", (w + 14, 90))
    return canvas


def check_video(path, fps):
    cap = cv2.VideoCapture(str(path))
    actual = {
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    first_ok, _ = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 31)
    last_ok, _ = cap.read()
    cap.release()
    assert first_ok and last_ok
    assert actual["frames"] == 32 and abs(actual["fps"] - fps) < 0.1
    assert (actual["width"], actual["height"]) == (2560, 774)
    actual["bytes"] = path.stat().st_size
    return actual


def main():
    with np.load(OLD / "selected32_inputs_baseline.npz", allow_pickle=False) as source:
        rgb = source["rgb"]
        source_ids = source["frame_indices"]
    with np.load(OUT / "depths_714_clip32.npz", allow_pickle=False) as source:
        depths = source["depths"]
        depth_ids = source["frame_indices"]
    assert rgb.shape == (32, 720, 1280, 3)
    assert depths.shape == (32, 720, 1280)
    assert np.array_equal(source_ids, np.arange(187, 219))
    assert np.array_equal(source_ids, depth_ids)
    assert np.isfinite(depths).all()
    palette = np.rint(np.asarray(cm.get_cmap("inferno").colors) * 255).astype(np.uint8)

    paths = {
        "original_speed_30fps": OUT / f"{NAME}_30fps.mp4",
        "slow_preview_10fps": OUT / f"{NAME}_slow10fps.mp4",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing video: {path}")

    writers = {
        label: imageio.get_writer(str(path), fps=fps, macro_block_size=1, codec="libx264", ffmpeg_params=["-crf", "18"])
        for (label, path), fps in zip(paths.items(), (30, 10))
    }
    try:
        for slot, source_frame in enumerate(source_ids):
            canvas = frame_image(rgb[slot], depths[slot], int(source_frame), palette)
            for writer in writers.values():
                writer.append_data(canvas)
            if slot == 17:
                imageio.imwrite(OUT / "rgb_depth_714_f204_preview.png", canvas)
    finally:
        for writer in writers.values():
            writer.close()

    report = {
        "source_frames": [187, 218],
        "frame_count": 32,
        "source_fps": 30,
        "model": "Metric Video Depth Anything Small vits, FP32",
        "input_size": 714,
        "actual_network_input_wh": [1274, 714],
        "depth_source": "depths_714_clip32.npz",
        "rgb_source": "../shuttle_diagnostic_20261016/selected32_inputs_baseline.npz",
        "depth_visualization": "Inferno; fixed 2.0 to 20.0 m; values outside this display range clipped; raw NPZ unchanged",
        "normal_speed": {"path": paths["original_speed_30fps"].name, **check_video(paths["original_speed_30fps"], 30)},
        "slow_preview": {"path": paths["slow_preview_10fps"].name, **check_video(paths["slow_preview_10fps"], 10)},
        "preview_png": "rgb_depth_714_f204_preview.png",
    }
    (OUT / "video_export_metadata.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
