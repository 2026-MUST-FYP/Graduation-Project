"""Synchronize the three packaged 3D trajectories with the original game video."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from panel import draw_panel, label


ROOT = Path(__file__).resolve().parent
PACKAGES = ROOT
OUTPUT = ROOT / 'results'
METHODS = (
    ('original', 'Original MonoTrack', (85, 85, 85)),
    ('joint', 'Modified MonoTrack', (210, 100, 20)),
    ('plane', 'FreeTrack geometry approximation', (20, 100, 230)),
)


def main():
    first = ROOT.parent / 'input'
    events = pd.read_csv(first / 'hits.csv')
    hits = events.loc[events.hit > 0, 'frame'].to_numpy()
    frames = np.arange(hits[0], hits[-1])
    fps = float((first / 'fps.txt').read_text())
    tracks = []
    for folder, _, _ in METHODS:
        track = pd.read_csv(PACKAGES / folder / '轨迹坐标.csv')
        if not np.array_equal(track.frame, frames):
            raise ValueError(f'Misaligned source frames in {folder}')
        tracks.append(track[['X', 'Y', 'Z']].to_numpy())
    metrics = pd.read_csv(OUTPUT / 'three_way_original_input.csv')
    coverage = [np.isfinite(track).all(axis=1).sum() for track in tracks]
    assert np.array_equal(coverage, metrics.output_frames)
    preview_indices = {130: '三种方法三维重建预览.png'}
    missing_frames = frames[~np.isfinite(tracks[2]).all(axis=1)]
    if len(missing_frames):
        preview_indices[int(missing_frames[len(missing_frames)//2])] = '三种方法三维重建缺帧预览.png'
    path = OUTPUT / '三种方法三维重建同步对比.mp4'
    source = cv2.VideoCapture(str(first / 'video.mp4'))
    source.set(cv2.CAP_PROP_POS_FRAMES, int(hits[0]))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1920, 720))
    written = 0
    try:
        if not source.isOpened() or not writer.isOpened():
            raise OSError('Cannot open comparison video input or output')
        for i, frame in enumerate(frames):
            ok, original = source.read()
            if not ok:
                raise OSError(f'Cannot decode source frame {frame}')
            shot = np.searchsorted(hits, frame, side='right')-1
            shot_start = hits[shot]-hits[0]
            canvas = np.full((720, 1920, 3), 255, np.uint8)
            canvas[:360, :640] = cv2.resize(original, (640, 360), interpolation=cv2.INTER_AREA)
            label(canvas, 'Three-way 3D reconstruction comparison', (675, 47), 1.13)
            label(canvas, f'Original frame {frame}  /  Shot {shot+1} of {len(hits)-1}', (677, 88), .73)
            label(canvas, 'Method', (677, 141), .65)
            label(canvas, '3D output frames', (1130, 141), .65)
            label(canvas, 'Max same-time seam', (1450, 141), .65)
            for j, ((_, title, color), row) in enumerate(zip(METHODS, metrics.itertuples())):
                y = 184 + 42*j
                label(canvas, title, (677, y), .72, color)
                label(canvas, f'{coverage[j]} / {len(frames)}', (1130, y), .72, color)
                label(canvas, f'{row.max_seam_m:.2f} m', (1450, y), .72, color)
                left = 640*j+3
                panel = canvas[367:687, left:left+634]
                draw_panel(panel, title, tracks[j][shot_start:i+1], i-shot_start, color)
            label(canvas, 'Court view and scale are fixed across panels. Trails restart at each annotated strike.',
                  (677, 323), .68)
            label(canvas, 'Offline single-camera estimates. Seam measures continuity. Measured 3D reference unavailable.',
                  (19, 708), .66)
            writer.write(canvas)
            if frame in preview_indices:
                cv2.imencode('.png', canvas)[1].tofile(str(OUTPUT / preview_indices[frame]))
            written += 1
    finally:
        source.release()
        writer.release()
    output = cv2.VideoCapture(str(path))
    decoded = 0
    while output.grab():
        decoded += 1
    output.release()
    assert decoded == written == len(frames)
    print(f'Verified {decoded} frames at {fps:g} fps. 3D coverage: {coverage}.')


if __name__ == '__main__':
    main()
