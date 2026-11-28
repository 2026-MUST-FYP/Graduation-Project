"""Render saved bounds-only results; no reconstruction and no source edits.

Two synchronized videos share a fixed view/range covering ALL A/experiment
points, including negative heights and out-of-court values.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from visualize_real_rally_3d import (
    Court3DRenderer, load_xyz_by_frame, draw_left_video_frame,
    open_video_writer, unicode_imwrite)
from visualize_endpoint_ablation import digest, verify_video

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent/'data/TrackNetV2/real_rally_work/real_rally_001'
DEFAULT = ROOT/'diagnostics/real_rally_001_bounds_ablation/20261023_bounds_v1'


class SharedRangeRenderer(Court3DRenderer):
    def __init__(self, title, color, limits, hit_frames):
        super().__init__(720, 720)
        self.title, self.color, self.limits = title, color, limits
        self.hit_frames = set(hit_frames)

    def render(self, frame_idx, xyz_by_frame, hit_value=0):
        ax = self.ax
        ax.clear()
        self._draw_court()
        status = 'no 3D reconstruction'
        warning = ''
        if frame_idx in xyz_by_frame:
            xyz = xyz_by_frame[frame_idx]
            frames = [f for f in range(frame_idx-19, frame_idx+1) if f in xyz_by_frame]
            tail = np.array([xyz_by_frame[f] for f in frames])
            # Dashed edge at each hit: adjacent-frame connection, not inferred motion.
            for j in range(1, len(frames)):
                edge = tail[j-1:j+1]
                at_hit = frames[j] in self.hit_frames
                ax.plot(edge[:, 0], edge[:, 1], edge[:, 2],
                        color='purple' if at_hit else self.color,
                        linestyle='--' if at_hit else '-', linewidth=2)
            ax.scatter(tail[:, 0], tail[:, 1], tail[:, 2], color=self.color, s=12, alpha=.45)
            ax.scatter(*[[v] for v in xyz], color=self.color, s=70)
            status = 'XYZ=({:.2f}, {:.2f}, {:.2f}) m'.format(*xyz)
            if not (0 <= xyz[0] <= 6.1 and 0 <= xyz[1] <= 13.4 and xyz[2] >= 0):
                warning = 'OUTSIDE XY COURT / BELOW GROUND'
        hit = {0: '', 1: ' | HIT: bottom', 2: ' | HIT: top'}[hit_value]
        ax.text2D(.02, .99, self.title, transform=ax.transAxes, fontsize=13, weight='bold', color=self.color)
        ax.text2D(.02, .94, 'frame {}{}'.format(frame_idx, hit), transform=ax.transAxes, fontsize=12)
        ax.text2D(.02, .89, status, transform=ax.transAxes, fontsize=11)
        ax.text2D(.02, .84, warning, transform=ax.transAxes, fontsize=10, color='red')
        ax.text2D(.02, .04, '20-frame tail | purple dash = hit boundary edge', transform=ax.transAxes, fontsize=9)
        ax.text2D(.02, .01, 'Shared axes; no smoothing or clipping; original timing', transform=ax.transAxes, fontsize=9)
        ax.set_xlim(*self.limits[0])
        ax.set_ylim(*self.limits[1][::-1])  # Larger Y is the image-bottom half.
        ax.set_zlim(*self.limits[2])
        ax.set_xlabel('X width (m)'); ax.set_ylabel('Y length (m)'); ax.set_zlabel('Z height (m)')
        ax.view_init(elev=23, azim=-62)
        ax.set_box_aspect(np.diff(self.limits, axis=1).ravel())
        ax.grid(True, alpha=.25)
        self.fig.subplots_adjust(left=.01, right=.94, bottom=.03, top=.97)
        self.canvas.draw()
        return cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, default=DEFAULT)
    p.add_argument('--data', type=Path, default=DATA)
    args = p.parse_args(); out = args.experiment.resolve()
    out.relative_to((ROOT/'diagnostics').resolve())
    inputs = [out/'A_original_frames.csv', out/'Bounds_sequential_frames.csv',
              args.data/'trajectory.csv', args.data/'hits.csv', args.data/'video.mp4']
    before = {str(path): digest(path) for path in inputs}
    tables, xyzs = zip(*[load_xyz_by_frame(path) for path in inputs[:2]])
    for table, xyz in zip(tables, xyzs):
        assert np.array_equal(table.frame, np.arange(29, 453)) and len(xyz) == 424
    points = np.vstack([table[['X', 'Y', 'Z']].values for table in tables] +
                       [np.array([[0, 0, 0], [6.1, 13.4, 3.5]])])
    limits = np.stack([points.min(axis=0)-.35, points.max(axis=0)+.35], axis=1)
    trajectory, hits = [pd.read_csv(path) for path in inputs[2:4]]
    cap = cv2.VideoCapture(str(inputs[4])); assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    assert n == len(trajectory) == len(hits) == 517 and abs(fps-30) < 1e-6
    outputs = [out/'visualization_Bounds_sequential.mp4', out/'visualization_A_vs_Bounds_sequential.mp4']
    previews = [out/('video_comparison_frame{}.png'.format(f)) for f in [112, 322, 373]]
    assert not any(path.exists() for path in outputs+previews), 'Refusing to overwrite videos/previews'
    hit_frames = hits.loc[hits.hit != 0, 'frame']
    renderers = [SharedRangeRenderer('A: original baseline', '#244b5a', limits, hit_frames),
                 SharedRangeRenderer('Bounds only: sequential', '#7754ac', limits, hit_frames)]
    sizes = [(2000, 720), (2720, 720)]
    writers = [open_video_writer(path, fps, size) for path, size in zip(outputs, sizes)]
    try:
        for f in range(n):
            ok, frame = cap.read()
            if not ok: raise RuntimeError('Unexpected video end at {}'.format(f))
            left = cv2.resize(draw_left_video_frame(frame, f, n, trajectory, hits), (1280, 720))
            a, b = [r.render(f, xyz, int(hits.iloc[f].hit)) for r, xyz in zip(renderers, xyzs)]
            pair, triple = np.hstack([left, b]), np.hstack([left, a, b])
            writers[0].write(pair); writers[1].write(triple)
            if f in [112, 322, 373]: unicode_imwrite(out/('video_comparison_frame{}.png'.format(f)), triple)
            if f % 50 == 0: print('Rendered {}/{}'.format(f, n-1), flush=True)
    finally:
        cap.release()
        for w in writers: w.release()
        for r in renderers: plt.close(r.fig)
    audit = {path.name: verify_video(path, n, fps, size) for path, size in zip(outputs, sizes)}
    assert before == {str(path): digest(path) for path in inputs}
    audit.update(inputs_unchanged=True, input_sha256=before, reconstruction_run=False,
                 shared_xyz_limits=limits.tolist(), frame_range=[29, 452],
                 no_reconstruction_frames='0..28 and 453..516',
                 boundary_dashes='Connect adjacent frames; not the same-time boundary gap metric')
    (out/'video_render_record.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
