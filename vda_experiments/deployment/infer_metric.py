"""Run unchanged upstream Video Depth Anything; add exports and measurements."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'Video-Depth-Anything'
sys.path.insert(0, str(REPO))
import cv2
import imageio.v2 as imageio
import matplotlib.cm as cm
import numpy as np
import torch
from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames, save_video


def metadata(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {path}')
    result = dict(width=int(cap.get(3)), height=int(cap.get(4)),
                  fps=cap.get(5), frames=int(cap.get(7)))
    cap.release()
    result['duration_seconds'] = result['frames'] / result['fps']
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--input-size', type=int, default=252)
    p.add_argument('--max-res', type=int, default=1280)
    p.add_argument('--max-len', type=int, default=-1)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--fp32', action='store_true')
    args = p.parse_args()
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this deployment')
    torch.set_num_threads(4)
    checkpoint = REPO / 'checkpoints/metric_video_depth_anything_vits.pth'
    config = dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384], metric=True)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  input=str(args.input.resolve()), source=metadata(args.input),
                  model='Metric-Video-Depth-Anything-Small', model_config=config,
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  repository='https://github.com/DepthAnything/Video-Depth-Anything',
                  commit=json.loads((ROOT/'provenance/upstream.json').read_text(encoding='utf-8'))['commit'],
                  python=sys.version, python_executable=sys.executable,
                  torch=torch.__version__, cuda_runtime=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  precision='float32' if args.fp32 else 'CUDA autocast float16; returned depths float32',
                  input_size=args.input_size, max_res=args.max_res, max_len=args.max_len,
                  target_fps=-1, temporal_stride=1, temporal_downsampling=False,
                  infer_len=32, overlap=10, streaming=False,
                  packages={n: importlib.metadata.version(n) for n in ['torch','torchvision','numpy','opencv-python','matplotlib','imageio','imageio-ffmpeg','einops','easydict','xformers']})
    model = VideoDepthAnything(**config)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'), strict=True)
    model = model.to('cuda').eval()
    frames, fps = read_video_frames(str(args.input), args.max_len, -1, args.max_res)
    report['decoded_shape_thwc'] = list(frames.shape)
    report['output_fps'] = fps
    report['decoded_spatial_downsampling'] = list(frames.shape[1:3]) != [report['source']['height'], report['source']['width']]
    # Use the exact upstream Resize and aspect-ratio rule to record tensor size.
    from video_depth_anything.util.transform import Resize
    h, w = frames.shape[1:3]
    size = args.input_size
    ratio = max(h,w) / min(h,w)
    if ratio > 1.78:
        size = round(int(size * 1.777 / ratio) / 14) * 14
    nw, nh = Resize(size, size, keep_aspect_ratio=True, ensure_multiple_of=14, resize_method='lower_bound').get_size(w,h)
    report['network_input_shape_btchw'] = [1,32,3,int(nh),int(nw)]
    report['network_spatial_downsampling'] = int(nh) < h or int(nw) < w
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    infer_start = time.perf_counter()
    print(json.dumps({'event':'inference_start','frames':len(frames),'network_shape':report['network_input_shape_btchw']}, ensure_ascii=True), flush=True)
    depths, fps = model.infer_video_depth(frames, fps, input_size=args.input_size, device='cuda', fp32=args.fp32)
    torch.cuda.synchronize()
    report['inference_seconds'] = time.perf_counter() - infer_start
    report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
    report['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
    report['depth_shape_thw'] = list(depths.shape)
    report['depth_dtype'] = str(depths.dtype)
    report['depth_finite'] = bool(np.isfinite(depths).all())
    report['depth_min'] = float(depths.min())
    report['depth_max'] = float(depths.max())
    report['depth_mean'] = float(depths.mean())
    report['inference_fps'] = len(depths) / report['inference_seconds']
    if not report['depth_finite'] or report['depth_max'] <= report['depth_min']:
        (args.output/'failed_run_metadata.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        raise RuntimeError(f'Invalid depth output: {report}')
    if len(depths) != len(frames):
        raise RuntimeError('RGB/depth frame count mismatch')
    (args.output/'inference_metadata.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    if not args.probe:
        npz = args.output / 'depths.npz'
        # Raw float32 predictions; no color normalization or depth quantization.
        np.savez_compressed(npz, depths=depths, fps=np.float64(fps),
                            frame_indices=np.arange(len(depths), dtype=np.int64),
                            timestamps_seconds=np.arange(len(depths), dtype=np.float64)/fps)
        save_video(frames, str(args.output/'rgb.mp4'), fps=fps)
        save_video(depths, str(args.output/'depth.mp4'), fps=fps, is_depths=True)
        colormap = np.array(cm.get_cmap('inferno').colors)
        lo, hi = depths.min(), depths.max()
        with imageio.get_writer(str(args.output/'rgb_depth.mp4'), fps=fps, macro_block_size=1,
                                codec='libx264', ffmpeg_params=['-crf','18']) as writer:
            for i, (rgb, depth) in enumerate(zip(frames, depths)):
                vis = (colormap[((depth-lo)/(hi-lo)*255).astype(np.uint8)]*255).astype(np.uint8)
                combined = np.concatenate([rgb,vis], axis=1)
                for label, x in [('RGB',12),('Metric depth (near: dark, far: bright)',w+12)]:
                    cv2.putText(combined,label,(x,28),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,0),4)
                    cv2.putText(combined,label,(x,28),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),1)
                writer.append_data(combined)
                if i == len(frames)//2:
                    imageio.imwrite(args.output/'preview.png', combined)
        report['outputs'] = {name:metadata(args.output/name) for name in ['rgb.mp4','depth.mp4','rgb_depth.mp4']}
        for name, meta in report['outputs'].items():
            if meta['frames'] != len(depths) or abs(meta['fps']-fps) > 0.01:
                raise RuntimeError(f'Export frame/FPS mismatch: {name}: {meta}')
        report['npz_bytes'] = npz.stat().st_size
    report['total_seconds'] = time.perf_counter() - start
    (args.output/'run_metadata.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
