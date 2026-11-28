
"""
Minimal manual annotation GUI for one real MonoTrack rally folder.

This tool does not run 3D reconstruction or any ML pipeline. It only edits:
  - court.out
  - hits.csv
  - rally_player_bottom.csv / rally_player_top.csv ankle columns

It never modifies trajectory.csv.
"""

import argparse
import shutil
from pathlib import Path
import sys
import types

import cv2
import numpy as np
import pandas as pd

if not hasattr(np, "NaN"):
    np.NaN = np.nan


COURT_LABELS = [
    "pts[0] lower-left  = lower baseline x left sideline",
    "pts[1] upper-left  = upper baseline x left sideline",
    "pts[2] upper-right = upper baseline x right sideline",
    "pts[3] lower-right = lower baseline x right sideline",
    "pts[4] left net pole top  = x=0 net-top post",
    "pts[5] right net pole top = x=6.1 net-top post",
]

COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2.0
RAW_COURT_OUTLINE = [(0, 1), (1, 2), (2, 3), (3, 0)]
MAPPED_CORNERS_OUTLINE = [(0, 1), (1, 3), (3, 2), (2, 0)]

COCO_JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

LEFT_KEYS = {ord("a"), ord("A"), 2424832, 81}
RIGHT_KEYS = {ord("d"), ord("D"), 2555904, 83}


def unicode_imwrite(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    encoded.tofile(str(path))


def import_monotrack_geometry():
    src_path = Path(__file__).resolve().parent / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    try:
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise
        sys.modules["ipywidgets"] = types.SimpleNamespace(Textarea=lambda *args, **kwargs: None)
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.rally_reconstructor import Court3D
    return read_court, court_points_to_corners_and_poles, Court3D


def project_uv(court3d, xyz):
    uv = court3d.project_uv(np.array(xyz, dtype=float))
    return tuple(np.round(uv).astype(int))


def draw_point_outline(image, points, edges, color, thickness=1):
    pts = np.array(points, dtype=np.int32)
    for a, b in edges:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, thickness)


def draw_projected_court(image, court3d):
    boundary_color = (0, 255, 0)
    inner_color = (255, 255, 0)
    net_color = (0, 128, 255)
    boundary = [
        [0, 0, 0],
        [COURT_W, 0, 0],
        [COURT_W, COURT_L, 0],
        [0, COURT_L, 0],
        [0, 0, 0],
    ]
    for a, b in zip(boundary, boundary[1:]):
        cv2.line(image, project_uv(court3d, a), project_uv(court3d, b), boundary_color, 2)

    y_lines = [
        0,
        2.5 / 44 * COURT_L,
        15.5 / 44 * COURT_L,
        NET_Y,
        COURT_L - 15.5 / 44 * COURT_L,
        COURT_L - 2.5 / 44 * COURT_L,
        COURT_L,
    ]
    x_lines = [0, 1.5 / 20 * COURT_W, COURT_W / 2, COURT_W - 1.5 / 20 * COURT_W, COURT_W]
    for y in y_lines:
        cv2.line(
            image,
            project_uv(court3d, [0, y, 0]),
            project_uv(court3d, [COURT_W, y, 0]),
            net_color if abs(y - NET_Y) < 1e-9 else inner_color,
            1,
        )
    for x in x_lines:
        cv2.line(
            image,
            project_uv(court3d, [x, 0, 0]),
            project_uv(court3d, [x, COURT_L, 0]),
            inner_color,
            1,
        )
    cv2.line(image, project_uv(court3d, [0, NET_Y, 0]), project_uv(court3d, [0, NET_Y, 1.55]), net_color, 3)
    cv2.line(image, project_uv(court3d, [COURT_W, NET_Y, 0]), project_uv(court3d, [COURT_W, NET_Y, 1.55]), net_color, 3)
    cv2.line(image, project_uv(court3d, [0, NET_Y, 1.55]), project_uv(court3d, [COURT_W, NET_Y, 1.55]), net_color, 3)


def ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(a, b, c, d):
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)


class RallyAnnotator:
    def __init__(self, rally_dir):
        self.rally_dir = Path(rally_dir)
        self.video_path = self.rally_dir / "video.mp4"
        self.trajectory_path = self.rally_dir / "trajectory.csv"
        self.hits_path = self.rally_dir / "hits.csv"
        self.bottom_pose_path = self.rally_dir / "rally_player_bottom.csv"
        self.top_pose_path = self.rally_dir / "rally_player_top.csv"
        self.court_path = self.rally_dir / "court.out"
        self.bad_court_backup_path = self.rally_dir / "court.out.bad_backup"

        self._validate_paths()
        self.trajectory = pd.read_csv(self.trajectory_path)
        self.hits = pd.read_csv(self.hits_path)
        self.bottom_pose = pd.read_csv(self.bottom_pose_path)
        self.top_pose = pd.read_csv(self.top_pose_path)
        self._validate_tables()

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.total_frames <= 0:
            self.total_frames = len(self.trajectory)

        self.frame_idx = 0
        self.playing = False
        self.mode = "browse"
        self.court_points = self._load_court_points()
        self.message = "Browse mode. Press H for help."
        self.window_name = "MonoTrack real rally annotator"

    def _validate_paths(self):
        required = [
            self.video_path,
            self.trajectory_path,
            self.hits_path,
            self.bottom_pose_path,
            self.top_pose_path,
        ]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)

    def _validate_tables(self):
        if len(self.trajectory) != len(self.hits):
            raise ValueError(f"trajectory rows ({len(self.trajectory)}) != hits rows ({len(self.hits)})")
        if len(self.bottom_pose) != len(self.trajectory):
            raise ValueError(f"bottom pose rows ({len(self.bottom_pose)}) != trajectory rows ({len(self.trajectory)})")
        if len(self.top_pose) != len(self.trajectory):
            raise ValueError(f"top pose rows ({len(self.top_pose)}) != trajectory rows ({len(self.trajectory)})")
        for col in ["Frame", "Visibility", "X", "Y"]:
            if col not in self.trajectory.columns:
                raise ValueError(f"trajectory.csv missing column {col}")
        for col in ["frame", "hit"]:
            if col not in self.hits.columns:
                raise ValueError(f"hits.csv missing column {col}")
        expected_frames = np.arange(len(self.hits))
        if not np.array_equal(self.hits["frame"].to_numpy(), expected_frames):
            raise ValueError("hits.csv frame column must be 0..N-1")
        for name, df in [("bottom", self.bottom_pose), ("top", self.top_pose)]:
            for col in ["frame", "left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"]:
                if col not in df.columns:
                    raise ValueError(f"{name} pose CSV missing column {col}")

    def _load_court_points(self):
        if not self.court_path.is_file():
            return []
        points = []
        with self.court_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(";")
                if len(parts) != 2:
                    print(f"[WARN] Ignoring malformed court line: {line}")
                    continue
                try:
                    points.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    print(f"[WARN] Ignoring malformed court line: {line}")
        if len(points) != 6:
            print(f"[WARN] court.out exists but has {len(points)} valid points, expected 6. It will be shown as incomplete.")
        return points[:6]

    def save_court(self):
        if len(self.court_points) != 6:
            self.message = f"Court has {len(self.court_points)}/6 points; not saved yet."
            return
        with self.court_path.open("w", encoding="utf-8", newline="\n") as f:
            for x, y in self.court_points:
                f.write(f"{x:.3f};{y:.3f}\n")
        self.message = f"Saved court.out with 6 points: {self.court_path}"
        self.run_court_reannotation_diagnostics()

    def backup_existing_court(self):
        if self.court_path.exists():
            shutil.copy2(self.court_path, self.bad_court_backup_path)
            self.message = f"Backed up old court.out to {self.bad_court_backup_path.name}. Click pts[0]/6."
            print(f"Backed up old court.out to: {self.bad_court_backup_path}")
        else:
            self.message = "No existing court.out to back up. Click pts[0]/6."

    def save_hits(self):
        self.hits.to_csv(self.hits_path, index=False)

    def save_pose(self, player_id):
        if player_id == 1:
            self.bottom_pose.to_csv(self.bottom_pose_path, index=False)
        elif player_id == 2:
            self.top_pose.to_csv(self.top_pose_path, index=False)

    def current_hit(self):
        return int(self.hits.at[self.frame_idx, "hit"])

    def current_pose_df(self, player_id):
        return self.bottom_pose if player_id == 1 else self.top_pose

    def set_hit(self, value):
        self.hits.at[self.frame_idx, "hit"] = int(value)
        self.save_hits()
        if value == 0:
            self.message = f"Cleared hit at frame {self.frame_idx}"
        else:
            who = "bottom" if value == 1 else "top"
            self.message = f"Marked frame {self.frame_idx} as hit={value} ({who} player). Press P then click foot center."

    def set_foot(self, player_id, x, y):
        # Pose.get_base() averages left/right ankles when both are valid. Using the same
        # non-zero coordinate for both ankles therefore returns exactly this foot-center.
        df = self.current_pose_df(player_id)
        for col, value in [
            ("left_ankle_x", x),
            ("left_ankle_y", y),
            ("right_ankle_x", x),
            ("right_ankle_y", y),
        ]:
            df.at[self.frame_idx, col] = float(value)
        self.save_pose(player_id)
        who = "bottom" if player_id == 1 else "top"
        self.message = f"Saved {who} foot center at frame {self.frame_idx}: ({x:.1f}, {y:.1f})"

    def get_foot(self, player_id, frame_idx=None):
        if frame_idx is None:
            frame_idx = self.frame_idx
        df = self.current_pose_df(player_id)
        vals = []
        for col in ["left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"]:
            value = pd.to_numeric(pd.Series([df.at[frame_idx, col]]), errors="coerce").iloc[0]
            vals.append(value)
        if any(pd.isna(v) for v in vals):
            return None
        lx, ly, rx, ry = vals
        if (lx == 0 and ly == 0 and rx == 0 and ry == 0):
            return None
        return ((float(lx) + float(rx)) / 2.0, (float(ly) + float(ry)) / 2.0)

    def get_hit_rows(self):
        return [(i, int(v)) for i, v in enumerate(self.hits["hit"].tolist()) if int(v) > 0]

    def construct_current_court3d(self):
        read_court, court_points_to_corners_and_poles, Court3D = import_monotrack_geometry()
        court_pts = read_court(str(self.court_path))
        corners, pole_tips = court_points_to_corners_and_poles(court_pts)
        return court_pts, corners, pole_tips, Court3D(corners, pole_tips)

    def raw_court_polygon_crosses(self):
        if len(self.court_points) < 4:
            return None
        # The corrected raw court.out order is lower-left, upper-left,
        # upper-right, lower-right. Its non-crossing boundary is 0-1-2-3-0.
        p = self.court_points
        return segments_intersect(p[0], p[1], p[2], p[3]) or segments_intersect(p[1], p[2], p[3], p[0])

    def run_court_reannotation_diagnostics(self):
        try:
            court_pts, corners, pole_tips, court3d = self.construct_current_court3d()
            frame = self.read_current_frame()
            overlay = frame.copy()
            draw_projected_court(overlay, court3d)
            for idx, pt in enumerate(court_pts):
                p = (int(round(pt[0])), int(round(pt[1])))
                cv2.circle(overlay, p, 7, (255, 0, 255), -1)
                cv2.putText(overlay, f"pts[{idx}]", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
            output = self.rally_dir / "court_geometry_after_reannotation.png"
            unicode_imwrite(output, overlay)
            crosses = self.raw_court_polygon_crosses()

            print()
            print("Court reannotation diagnostics")
            print("saved overlay:", output)
            print("raw court polygon crosses:", crosses)
            print("Court3D corners passed by source mapping [pts[1], pts[2], pts[0], pts[3]]:")
            print("Mapped-corners display outline is 0->1->3->2->0 because corners are [UL, UR, LL, LR].")
            for i, c in enumerate(corners):
                print(f"  corners[{i}] = ({c[0]:.3f}, {c[1]:.3f})")
            print("pole tips:", pole_tips)
            self.print_hit_foot_court_table(court3d)
            if crosses:
                self.message = "Saved court, but raw polygon crosses. Inspect overlay; do not run reconstruction."
            else:
                self.message = "Saved court and diagnostics. Inspect overlay before reconstruction."
        except Exception as exc:
            self.message = f"Saved court, but diagnostic failed: {exc!r}"
            print("Court reannotation diagnostic failed:", repr(exc))

    def print_hit_foot_court_table(self, court3d=None):
        if court3d is None:
            _court_pts, _corners, _pole_tips, court3d = self.construct_current_court3d()
        print()
        print("Hit foot pixel -> court XY after current court.out")
        print("frame | player | foot pixel | court X | court Y | in_court | half_check")
        in_count = 0
        total = 0
        for frame, player_id in self.get_hit_rows():
            foot = self.get_foot(player_id, frame)
            if foot is None:
                print(f"{frame:4d} | {player_id} | MISSING | nan | nan | False | missing foot")
                continue
            uv = court3d.pixel_to_court(foot)
            court_x = float(uv[0] * COURT_W)
            court_y = float(uv[1] * COURT_L)
            in_court = 0 <= court_x <= COURT_W and 0 <= court_y <= COURT_L
            if in_court:
                in_count += 1
            total += 1
            if player_id == 1:
                half_check = "bottom-ok" if court_y > NET_Y else "bottom-on-top-half"
            else:
                half_check = "top-ok" if court_y < NET_Y else "top-on-bottom-half"
            print(f"{frame:4d} | {player_id} | ({foot[0]:.1f}, {foot[1]:.1f}) | {court_x:.3f} | {court_y:.3f} | {in_court} | {half_check}")
        print(f"in-court feet: {in_count}/{total}")

    def seek(self, delta):
        self.frame_idx = int(np.clip(self.frame_idx + delta, 0, min(self.total_frames, len(self.trajectory)) - 1))

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.mode == "court":
            if len(self.court_points) < 6:
                self.court_points.append((float(x), float(y)))
                if len(self.court_points) == 6:
                    self.save_court()
                    self.mode = "browse"
                else:
                    self.message = f"Saved pts[{len(self.court_points) - 1}]. Click {COURT_LABELS[len(self.court_points)]}."
            return
        if self.mode == "foot":
            hit = self.current_hit()
            if hit not in [1, 2]:
                self.message = "Current frame has no hit=1/2. Press 1 or 2 before foot annotation."
                self.mode = "browse"
                return
            self.set_foot(hit, x, y)
            self.mode = "browse"

    def draw_text_lines(self, image, lines, x=12, y=24, color=(255, 255, 255), bg=(0, 0, 0)):
        for i, text in enumerate(lines):
            yy = y + i * 22
            cv2.putText(image, text, (x + 1, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.56, bg, 3, cv2.LINE_AA)
            cv2.putText(image, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 1, cv2.LINE_AA)

    def draw_annotations(self, image):
        row = self.trajectory.iloc[self.frame_idx]
        visibility = int(row["Visibility"]) if not pd.isna(row["Visibility"]) else 0
        shuttle_x = float(row["X"]) if not pd.isna(row["X"]) else 0.0
        shuttle_y = float(row["Y"]) if not pd.isna(row["Y"]) else 0.0
        hit = self.current_hit()

        if visibility == 1 and shuttle_x != 0 and shuttle_y != 0:
            p = (int(round(shuttle_x)), int(round(shuttle_y)))
            cv2.circle(image, p, 8, (0, 255, 255), 2)
            cv2.circle(image, p, 2, (0, 0, 255), -1)
            cv2.putText(image, "shuttle", (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

        for idx, (x, y) in enumerate(self.court_points, start=1):
            p = (int(round(x)), int(round(y)))
            cv2.circle(image, p, 6, (255, 0, 255), -1)
            cv2.putText(image, str(idx), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        if len(self.court_points) == 6:
            # Raw court.out order is LL, UL, UR, LR, so its visual perimeter is 0->1->2->3->0.
            draw_point_outline(image, self.court_points[:4], RAW_COURT_OUTLINE, (255, 0, 255), 1)
            cv2.line(image, tuple(np.array(self.court_points[4], dtype=np.int32)), tuple(np.array(self.court_points[5], dtype=np.int32)), (0, 255, 0), 2)

        if hit in [1, 2]:
            foot = self.get_foot(hit)
            who = "bottom" if hit == 1 else "top"
            color = (0, 200, 0) if hit == 1 else (255, 128, 0)
            cv2.putText(image, f"HIT={hit} {who}", (12, self.height - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3, cv2.LINE_AA)
            if foot is not None:
                p = (int(round(foot[0])), int(round(foot[1])))
                cv2.drawMarker(image, p, color, cv2.MARKER_CROSS, 24, 3)
                cv2.circle(image, p, 6, color, 2)
                cv2.putText(image, "foot", (p[0] + 10, p[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        if self.mode == "court":
            next_idx = len(self.court_points) + 1
            if next_idx <= 6:
                self.draw_text_lines(
                    image,
                    [
                        "COURT REANNOTATION MODE",
                        "Click points in source-required raw court.out order:",
                        f"{COURT_LABELS[next_idx - 1]}",
                        "Reason: source maps corners = [pts[1], pts[2], pts[0], pts[3]]",
                        "R: backup old court.out again and restart",
                    ],
                    y=120,
                    color=(255, 0, 255),
                )
        elif self.mode == "foot":
            self.draw_text_lines(image, ["FOOT MODE", "Click hitting player's foot center", "Esc/P: cancel"], y=120, color=(0, 255, 0))

        lines = [
            f"frame {self.frame_idx}/{min(self.total_frames, len(self.trajectory)) - 1}  total={self.total_frames}  fps={self.fps:.3f}",
            f"shuttle: vis={visibility} X={shuttle_x:.1f} Y={shuttle_y:.1f}  hit={hit}",
            f"mode={self.mode}  playing={self.playing}  court={len(self.court_points)}/6",
            self.message,
        ]
        self.draw_text_lines(image, lines)
        return image

    def read_current_frame(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {self.frame_idx}")
        return frame

    def print_help(self):
        print()
        print("Key bindings:")
        print("  Space       play / pause")
        print("  A or Left   previous frame")
        print("  D or Right  next frame")
        print("  J           back 5 frames")
        print("  L           forward 5 frames")
        print("  C           enter court annotation mode")
        print("  R           backup old court.out to court.out.bad_backup, clear points, re-enter court mode")
        print("  1           mark current frame hit=1 bottom player")
        print("  2           mark current frame hit=2 top player")
        print("  0           clear current frame hit")
        print("  P           foot mode: click hitting player's foot center")
        print("  H           print this help")
        print("  Q or Esc    save and quit")
        print()

    def handle_key(self, key):
        if key == -1:
            return True
        if key in [27, ord("q"), ord("Q")]:
            return False
        if key == 32:
            self.playing = not self.playing
            self.message = "Playing" if self.playing else "Paused"
        elif key in LEFT_KEYS:
            self.playing = False
            self.seek(-1)
        elif key in RIGHT_KEYS:
            self.playing = False
            self.seek(1)
        elif key in [ord("j"), ord("J")]:
            self.playing = False
            self.seek(-5)
        elif key in [ord("l"), ord("L")]:
            self.playing = False
            self.seek(5)
        elif key in [ord("c"), ord("C")]:
            self.playing = False
            self.mode = "court"
            self.message = f"Court mode. Click {COURT_LABELS[min(len(self.court_points), 5)]}. Press R to restart with backup."
        elif key in [ord("r"), ord("R")]:
            self.playing = False
            self.backup_existing_court()
            self.court_points = []
            self.mode = "court"
            print()
            print("Correct raw court.out order required by current MonoTrack source:")
            for label in COURT_LABELS:
                print(" ", label)
            print("Source then maps corners = [pts[1], pts[2], pts[0], pts[3]].")
        elif key == ord("1"):
            self.playing = False
            self.set_hit(1)
        elif key == ord("2"):
            self.playing = False
            self.set_hit(2)
        elif key == ord("0"):
            self.playing = False
            self.set_hit(0)
        elif key in [ord("p"), ord("P")]:
            self.playing = False
            if self.mode == "foot":
                self.mode = "browse"
                self.message = "Cancelled foot mode."
            else:
                hit = self.current_hit()
                if hit not in [1, 2]:
                    self.message = "Cannot annotate foot: current frame has no hit=1/2."
                else:
                    self.mode = "foot"
                    self.message = "Foot mode. Click hitting player's foot center."
        elif key in [ord("h"), ord("H")]:
            self.print_help()
        return True

    def summarize(self):
        print()
        print("Annotation summary")
        print("court complete:", len(self.court_points) == 6, f"({len(self.court_points)}/6)")
        hit_rows = [(i, int(v)) for i, v in enumerate(self.hits["hit"].tolist()) if int(v) > 0]
        print("hit frames:", hit_rows)
        print("hit count:", len(hit_rows))
        missing_foot = []
        for frame, player_id in hit_rows:
            foot = self.get_foot(player_id, frame)
            who = "bottom" if player_id == 1 else "top"
            if foot is None:
                missing_foot.append((frame, player_id))
                print(f"  frame {frame}: hit={player_id} {who}, foot=MISSING")
            else:
                print(f"  frame {frame}: hit={player_id} {who}, foot=({foot[0]:.1f}, {foot[1]:.1f})")
        print("missing foot annotations:", missing_foot)
        ready = len(self.court_points) == 6 and len(hit_rows) >= 2 and not missing_foot
        print("ready for structural check:", ready)
        if ready:
            print("Run:")
            print(f'python prepare_real_rally_input.py "{self.rally_dir}" --fps {self.fps:g}')
        else:
            print("Before reconstruction, finish court, at least two hits, and foot annotation for every hit frame.")

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, min(self.width, 1280), min(self.height, 720))
        cv2.setMouseCallback(self.window_name, self.on_mouse)
        self.print_help()

        delay_play = max(1, int(round(1000.0 / self.fps))) if self.fps > 0 else 33
        try:
            while True:
                frame = self.read_current_frame()
                shown = self.draw_annotations(frame)
                cv2.imshow(self.window_name, shown)
                delay = delay_play if self.playing else 0
                key = cv2.waitKeyEx(delay)
                if not self.handle_key(key):
                    break
                if self.playing:
                    self.seek(1)
                    if self.frame_idx >= min(self.total_frames, len(self.trajectory)) - 1:
                        self.playing = False
                        self.message = "Reached final frame."
        finally:
            self.save_hits()
            self.cap.release()
            cv2.destroyAllWindows()
            self.summarize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "rally_dir",
        nargs="?",
        default=r"D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001",
        help="real_rally_001 folder containing video.mp4, trajectory.csv, hits.csv, and pose CSVs",
    )
    args = parser.parse_args()
    annotator = RallyAnnotator(args.rally_dir)
    annotator.run()


if __name__ == "__main__":
    main()
