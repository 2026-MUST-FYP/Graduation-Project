"""
Offline visualization for one real MonoTrack rally 3D reconstruction.

Reads existing inputs only and renders:
  - visualization_baseline_aligned.mp4
  - visualization_3d_only_baseline_aligned.mp4

This script does not run reconstruction and does not modify annotations or
MonoTrack source code.
"""

import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2.0
NET_H = 1.55
TAIL_FRAMES = 20
RIGHT_W = 720
RIGHT_H = 720
DEFAULT_RALLY_DIR = Path(
    r"D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001"
)


def unicode_imwrite(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    encoded.tofile(str(path))


def open_video_writer(path, fps, size):
    path = str(path)
    fourcc_candidates = ["mp4v", "avc1", "XVID"]
    last_writer = None
    for fourcc_name in fourcc_candidates:
        fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
        writer = cv2.VideoWriter(path, fourcc, fps, size)
        if writer.isOpened():
            return writer
        last_writer = writer
        writer.release()
    raise RuntimeError(f"Cannot open VideoWriter for {path}; tried {fourcc_candidates}")


def draw_label(img, text, xy, color=(255, 255, 255), scale=0.65, thickness=2):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(img, str(text), (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_left_video_frame(frame, frame_idx, total_frames, trajectory, hits):
    out = frame.copy()
    h, w = out.shape[:2]
    hit_value = 0
    if frame_idx < len(hits):
        hit_value = int(hits.at[frame_idx, "hit"])

    if frame_idx < len(trajectory):
        tr = trajectory.iloc[frame_idx]
        visibility = int(tr.get("Visibility", 0)) if not pd.isna(tr.get("Visibility", 0)) else 0
        x = float(tr.get("X", 0)) if not pd.isna(tr.get("X", 0)) else 0.0
        y = float(tr.get("Y", 0)) if not pd.isna(tr.get("Y", 0)) else 0.0
        if visibility == 1 and x != 0 and y != 0:
            p = (int(round(x)), int(round(y)))
            cv2.circle(out, p, 9, (0, 255, 255), 2)
            cv2.circle(out, p, 3, (0, 0, 255), -1)
            draw_label(out, "2D shuttle", (p[0] + 10, p[1] - 10), color=(0, 255, 255), scale=0.55, thickness=1)

    draw_label(out, f"frame {frame_idx}/{total_frames - 1}", (16, 30), color=(255, 255, 255), scale=0.75, thickness=2)
    if hit_value == 1:
        draw_label(out, "HIT: bottom player", (16, 62), color=(0, 255, 0), scale=0.75, thickness=2)
    elif hit_value == 2:
        draw_label(out, "HIT: top player", (16, 62), color=(255, 160, 0), scale=0.75, thickness=2)
    else:
        draw_label(out, "HIT: none", (16, 62), color=(180, 180, 180), scale=0.6, thickness=1)

    draw_label(out, "original video + TrackNetV2 2D annotation", (16, h - 18), color=(255, 255, 255), scale=0.58, thickness=1)
    return out


class Court3DRenderer:
    def __init__(self, width=RIGHT_W, height=RIGHT_H):
        self.width = int(width)
        self.height = int(height)
        self.fig = plt.figure(figsize=(self.width / 100.0, self.height / 100.0), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111, projection="3d")

    def _draw_court(self):
        ax = self.ax
        # Ground plane.
        ground = [
            [(0, 0, 0), (COURT_W, 0, 0), (COURT_W, COURT_L, 0), (0, COURT_L, 0)]
        ]
        poly = Poly3DCollection(ground, alpha=0.08, facecolor="lightgreen", edgecolor="none")
        ax.add_collection3d(poly)

        # Boundary and basic court lines.
        boundary = np.array([[0, 0, 0], [COURT_W, 0, 0], [COURT_W, COURT_L, 0], [0, COURT_L, 0], [0, 0, 0]])
        ax.plot(boundary[:, 0], boundary[:, 1], boundary[:, 2], color="black", linewidth=2)

        y_lines = [0, 2.5 / 44 * COURT_L, 15.5 / 44 * COURT_L, NET_Y, COURT_L - 15.5 / 44 * COURT_L, COURT_L - 2.5 / 44 * COURT_L, COURT_L]
        x_lines = [0, 1.5 / 20 * COURT_W, COURT_W / 2, COURT_W - 1.5 / 20 * COURT_W, COURT_W]
        for y in y_lines:
            color = "tab:orange" if abs(y - NET_Y) < 1e-9 else "gray"
            lw = 2 if abs(y - NET_Y) < 1e-9 else 0.8
            ax.plot([0, COURT_W], [y, y], [0, 0], color=color, linewidth=lw, alpha=0.8)
        for x in x_lines:
            ax.plot([x, x], [0, COURT_L], [0, 0], color="gray", linewidth=0.8, alpha=0.8)

        # Net plane outline and top line.
        ax.plot([0, 0], [NET_Y, NET_Y], [0, NET_H], color="tab:orange", linewidth=2)
        ax.plot([COURT_W, COURT_W], [NET_Y, NET_Y], [0, NET_H], color="tab:orange", linewidth=2)
        ax.plot([0, COURT_W], [NET_Y, NET_Y], [NET_H, NET_H], color="tab:orange", linewidth=3)
        net_plane = [[(0, NET_Y, 0), (COURT_W, NET_Y, 0), (COURT_W, NET_Y, NET_H), (0, NET_Y, NET_H)]]
        ax.add_collection3d(Poly3DCollection(net_plane, alpha=0.08, facecolor="orange", edgecolor="orange"))

    def render(self, frame_idx, xyz_by_frame, hit_value=0):
        ax = self.ax
        ax.clear()
        self._draw_court()

        if frame_idx in xyz_by_frame:
            xyz = xyz_by_frame[frame_idx]
            tail_frames = [f for f in range(frame_idx - TAIL_FRAMES + 1, frame_idx + 1) if f in xyz_by_frame]
            if tail_frames:
                tail = np.array([xyz_by_frame[f] for f in tail_frames], dtype=float)
                ax.plot(tail[:, 0], tail[:, 1], tail[:, 2], color="tab:red", linewidth=2.5, alpha=0.9)
                ax.scatter(tail[:-1, 0], tail[:-1, 1], tail[:-1, 2], color="tab:red", s=12, alpha=0.45)
            ax.scatter([xyz[0]], [xyz[1]], [xyz[2]], color="red", s=70, depthshade=True)
            status = f"XYZ=({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m"
        else:
            status = "no 3D reconstruction"

        hit_text = ""
        if hit_value == 1:
            hit_text = " | HIT: bottom"
        elif hit_value == 2:
            hit_text = " | HIT: top"

        ax.text2D(0.03, 0.96, f"frame {frame_idx}{hit_text}", transform=ax.transAxes, fontsize=12, weight="bold")
        ax.text2D(0.03, 0.91, status, transform=ax.transAxes, fontsize=11)
        ax.text2D(0.03, 0.86, f"tail: previous {TAIL_FRAMES} frames", transform=ax.transAxes, fontsize=10)

        ax.set_xlim(0, COURT_W)
        # MonoTrack maps image-bottom (the bottom player's half) to larger Y.
        # Put that half at the near side of the rendered court so the 3D view
        # has the same upper/lower orientation as the source video. This only
        # reverses the display axis; reconstructed XYZ values remain untouched.
        ax.set_ylim(COURT_L, 0)
        ax.set_zlim(0, 6.0)
        ax.set_xlabel("X width (m)")
        ax.set_ylabel("Y length (m)")
        ax.set_zlabel("Z height (m)")
        ax.view_init(elev=23, azim=-62)
        ax.set_box_aspect((COURT_W, COURT_L, 4.5))
        ax.grid(True, alpha=0.25)
        self.fig.tight_layout(pad=0.4)

        self.canvas.draw()
        rgba = np.asarray(self.canvas.buffer_rgba())
        rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return rgb


def load_xyz_by_frame(recon_path):
    recon = pd.read_csv(recon_path)
    required = {"frame", "X", "Y", "Z"}
    missing = required - set(recon.columns)
    if missing:
        raise ValueError(f"{recon_path} missing columns: {sorted(missing)}")
    xyz_by_frame = {}
    for _, row in recon.iterrows():
        frame = int(row["frame"])
        xyz = np.array([row["X"], row["Y"], row["Z"]], dtype=float)
        if np.isfinite(xyz).all():
            xyz_by_frame[frame] = xyz
    return recon, xyz_by_frame


def render_videos(rally_dir, max_frames=None):
    video_path = rally_dir / "video.mp4"
    trajectory_path = rally_dir / "trajectory.csv"
    hits_path = rally_dir / "hits.csv"
    recon_path = rally_dir / "reconstructed_3d_baseline_aligned.csv"

    for path in [video_path, trajectory_path, hits_path, recon_path]:
        if not path.is_file():
            raise FileNotFoundError(path)

    trajectory = pd.read_csv(trajectory_path)
    hits = pd.read_csv(hits_path)
    recon, xyz_by_frame = load_xyz_by_frame(recon_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total_frames <= 0:
        total_frames = len(trajectory)
    if max_frames is not None:
        total_frames = min(total_frames, int(max_frames))

    renderer = Court3DRenderer(RIGHT_W, RIGHT_H)
    left_w = int(round(video_w * RIGHT_H / video_h))
    combined_size = (left_w + RIGHT_W, RIGHT_H)
    only3d_size = (RIGHT_W, RIGHT_H)

    out_combined_path = rally_dir / "visualization_baseline_aligned.mp4"
    out_3d_path = rally_dir / "visualization_3d_only_baseline_aligned.mp4"
    writer_combined = open_video_writer(out_combined_path, fps, combined_size)
    writer_3d = open_video_writer(out_3d_path, fps, only3d_size)

    print("Input video:", video_path)
    print("frames:", total_frames, "fps:", fps, "size:", video_w, "x", video_h)
    print("3D reconstruction frame range:", int(recon["frame"].min()), "to", int(recon["frame"].max()), "rows:", len(recon))
    print("Writing:", out_combined_path)
    print("Writing:", out_3d_path)

    try:
        for frame_idx in range(total_frames):
            ok, frame = cap.read()
            if not ok:
                print(f"[WARN] Video ended early at frame {frame_idx}")
                break
            hit_value = int(hits.at[frame_idx, "hit"]) if frame_idx < len(hits) else 0
            left = draw_left_video_frame(frame, frame_idx, total_frames, trajectory, hits)
            left = cv2.resize(left, (left_w, RIGHT_H), interpolation=cv2.INTER_AREA)
            right = renderer.render(frame_idx, xyz_by_frame, hit_value=hit_value)
            combined = np.hstack([left, right])
            writer_combined.write(combined)
            writer_3d.write(right)
            if frame_idx % 50 == 0:
                print(f"rendered frame {frame_idx}/{total_frames - 1}")
    finally:
        cap.release()
        writer_combined.release()
        writer_3d.release()
        plt.close(renderer.fig)

    print("Done.")
    print("Saved combined visualization:", out_combined_path)
    print("Saved 3D-only visualization:", out_3d_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    parser.add_argument("--max-frames", type=int, default=None, help="Optional debug limit; omit for full video.")
    args = parser.parse_args()
    render_videos(args.rally_dir, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
