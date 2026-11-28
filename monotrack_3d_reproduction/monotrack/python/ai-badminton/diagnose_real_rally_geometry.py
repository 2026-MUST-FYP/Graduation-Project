
"""
Diagnose geometry inputs for one prepared real MonoTrack rally.

This script is read-only with respect to annotation inputs:
  - does not modify court.out
  - does not modify trajectory.csv
  - does not modify hits.csv
  - does not modify pose CSV files
  - does not run RallyReconstructor.reconstruct()
  - does not run TrackNet / MMPose / HitNet

It writes diagnostic artifacts only:
  - court_geometry_diagnostic.png
  - foot_geometry_diagnostic/*.png
  - real_rally_geometry_diagnostic.txt
  - foot_court_xy_diagnostic.csv
"""

import argparse
import sys
import textwrap
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

if not hasattr(np, "NaN"):
    np.NaN = np.nan

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2.0
MAPPED_CORNERS_OUTLINE = [(0, 1), (1, 3), (3, 2), (2, 0)]
DEFAULT_RALLY_DIR = Path(
    r"D:\??\????\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001"
)
RAW_POINT_MEANINGS_FROM_COURT_README = [
    "lower baseline x left sideline",
    "lower baseline x right sideline",
    "upper baseline x left sideline",
    "upper baseline x right sideline",
    "left net pole top / left net-pole intersection with top of net",
    "right net pole top / right net-pole intersection with top of net",
]


def import_monotrack_geometry():
    try:
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise
        # court.py imports ipywidgets only for notebook manual-label UI.
        # This diagnostic script does not use that UI, so a minimal import stub
        # lets us reuse the original Court/read_court code without editing source.
        sys.modules["ipywidgets"] = types.SimpleNamespace(Textarea=lambda *args, **kwargs: None)
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.pose import Pose, read_player_poses
    from ai_badminton.rally_reconstructor import Court3D

    return read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Court3D


MONOTRACK_POSE_CLASS = None


class Tee:
    def __init__(self, path):
        self.path = path
        self.file = path.open("w", encoding="utf-8", newline="\n")

    def write(self, text=""):
        print(text)
        self.file.write(str(text) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def load_video_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_idx} from {video_path}")
    return frame, total, fps


def draw_label(img, text, org, color=(255, 255, 255), scale=0.55, thickness=1):
    x, y = int(org[0]), int(org[1])
    cv2.putText(img, str(text), (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_point(img, pt, label, color, radius=6):
    p = (int(round(pt[0])), int(round(pt[1])))
    cv2.circle(img, p, radius, color, -1)
    draw_label(img, label, (p[0] + 8, p[1] - 8), color=color, scale=0.65, thickness=2)


def unicode_imwrite(path, image):
    path = Path(path)
    ext = path.suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for {path}")
    encoded.tofile(str(path))


def project(court3d, xyz):
    uv = court3d.project_uv(np.array(xyz, dtype=float))
    return tuple(np.round(uv).astype(int))


def draw_point_outline(img, points, edges, color, thickness=2):
    pts = np.array(points, dtype=np.int32)
    for a, b in edges:
        cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, thickness)


def draw_projected_court(img, court3d):
    color_boundary = (0, 255, 0)
    color_inner = (255, 255, 0)
    color_net = (0, 128, 255)

    # Boundary rectangle in MonoTrack 3D court coordinates.
    boundary = [
        [0, 0, 0], [COURT_W, 0, 0], [COURT_W, COURT_L, 0], [0, COURT_L, 0], [0, 0, 0]
    ]
    for a, b in zip(boundary, boundary[1:]):
        cv2.line(img, project(court3d, a), project(court3d, b), color_boundary, 2)

    # Several useful badminton court transverse lines, in meters along y.
    y_lines = [0, 2.5 / 44 * COURT_L, 15.5 / 44 * COURT_L, NET_Y, COURT_L - 15.5 / 44 * COURT_L, COURT_L - 2.5 / 44 * COURT_L, COURT_L]
    x_lines = [0, 1.5 / 20 * COURT_W, COURT_W / 2, COURT_W - 1.5 / 20 * COURT_W, COURT_W]

    for y in y_lines:
        cv2.line(img, project(court3d, [0, y, 0]), project(court3d, [COURT_W, y, 0]), color_net if abs(y - NET_Y) < 1e-9 else color_inner, 1)
        draw_label(img, f"y={y:.2f}", project(court3d, [COURT_W, y, 0]), color=color_inner, scale=0.38)

    for x in x_lines:
        cv2.line(img, project(court3d, [x, 0, 0]), project(court3d, [x, COURT_L, 0]), color_inner, 1)

    # Net posts and top line.
    cv2.line(img, project(court3d, [0, NET_Y, 0]), project(court3d, [0, NET_Y, 1.55]), color_net, 3)
    cv2.line(img, project(court3d, [COURT_W, NET_Y, 0]), project(court3d, [COURT_W, NET_Y, 1.55]), color_net, 3)
    cv2.line(img, project(court3d, [0, NET_Y, 1.55]), project(court3d, [COURT_W, NET_Y, 1.55]), color_net, 3)


def pose_from_row(row):
    if MONOTRACK_POSE_CLASS is None:
        raise RuntimeError("MonoTrack Pose class has not been imported")
    pose = MONOTRACK_POSE_CLASS()
    pose.init_from_kparray(row.tolist())
    return pose


def numeric_pose_value(df, frame, col):
    return pd.to_numeric(pd.Series([df.at[frame, col]]), errors="coerce").iloc[0]


def get_ankles_and_base(poses, player_id, frame):
    df = poses[player_id - 1]
    pose = pose_from_row(df.iloc[frame])
    left = pose.kp[15].copy()
    right = pose.kp[16].copy()
    base = pose.get_base().copy()
    return left, right, base


def hit_frames(hits):
    return [(i, int(v)) for i, v in enumerate(hits["hit"].tolist()) if int(v) > 0]


def diagnose_court_points(court_pts, corners, pole_tips, out):
    out.write("Court point diagnosis")
    out.write("Raw court.out points, as read by read_court():")
    for i, pt in enumerate(court_pts):
        meaning = RAW_POINT_MEANINGS_FROM_COURT_README[i] if i < len(RAW_POINT_MEANINGS_FROM_COURT_README) else "unknown"
        out.write(f"  pts[{i}] = ({pt[0]:.3f}, {pt[1]:.3f})  # {meaning}")
    out.write("")
    out.write("MonoTrack court_points_to_corners(pts) returns [pts[1], pts[2], pts[0], pts[3]].")
    out.write("These corners are passed to Court(corners) and Court3D(corners, pole_tips):")
    out.write("Display note: these corners are [UL, UR, LL, LR], so the visual outline is 0->1->3->2->0, not 0->1->2->3->0.")
    for i, pt in enumerate(corners):
        out.write(f"  corners[{i}] = ({pt[0]:.3f}, {pt[1]:.3f})")
    out.write("Pole tips passed to Court3D = [pts[4], pts[5]]:")
    for i, pt in enumerate(pole_tips):
        out.write(f"  pole_tips[{i}] = ({pt[0]:.3f}, {pt[1]:.3f})")
    out.write("")
    out.write("Source confirmation:")
    out.write("  court-detection/README.md says the output is one x;y point per line in the exact six-point order listed above.")
    out.write("  court.py read_court() parses every line by semicolon ';'.")
    out.write("  court.py court_points_to_corners_and_poles() returns court_points_to_corners(pts), [pts[4], pts[5]].")
    out.write("  pipeline_clean.py uses court_points_to_corners_and_poles(court_pts) before Court3D.")
    out.write("Conclusion to check visually: the manual six-point order is intended to match the court-detection README order; the nontrivial part is the internal [1,2,0,3] reordering before Court/Court3D.")
    out.write("")


def create_court_overlay(rally_dir, court_pts, court3d, hit_list, out):
    video_path = rally_dir / "video.mp4"
    frame_idx = hit_list[0][0] if hit_list else 0
    img, total, fps = load_video_frame(video_path, frame_idx)
    overlay = img.copy()
    draw_projected_court(overlay, court3d)
    corners = [court_pts[1], court_pts[2], court_pts[0], court_pts[3]]
    draw_point_outline(overlay, corners, MAPPED_CORNERS_OUTLINE, (255, 0, 255), 2)
    for i, pt in enumerate(court_pts, start=1):
        draw_point(overlay, pt, str(i), (255, 0, 255), radius=6)
    draw_label(overlay, f"court geometry diagnostic frame={frame_idx}, video total={total}, fps={fps:.3f}", (14, 28), color=(255, 255, 255), scale=0.7, thickness=2)
    output = rally_dir / "court_geometry_diagnostic.png"
    unicode_imwrite(output, overlay)
    out.write(f"Saved court geometry overlay: {output}")
    out.write("")


def foot_to_court_table(court3d, poses, hits, out):
    rows = []
    out.write("Hit foot pixel -> court XY diagnosis")
    out.write("frame | player | left ankle px | right ankle px | Pose.get_base px | normalized court uv | court X m | court Y m | flags")
    for frame, player_id in hit_frames(hits):
        left, right, base = get_ankles_and_base(poses, player_id, frame)
        uv = court3d.pixel_to_court(base)
        court_xy = np.array([uv[0] * COURT_W, uv[1] * COURT_L], dtype=float)
        flags = []
        if not (0 <= court_xy[0] <= COURT_W):
            flags.append("X_OUT_OF_COURT")
        if not (0 <= court_xy[1] <= COURT_L):
            flags.append("Y_OUT_OF_COURT")
        if player_id == 1 and court_xy[1] <= NET_Y:
            flags.append("BOTTOM_ON_TOP_HALF_BY_COURT_Y")
        if player_id == 2 and court_xy[1] >= NET_Y:
            flags.append("TOP_ON_BOTTOM_HALF_BY_COURT_Y")
        for name, value, target in [("X", court_xy[0], [0, COURT_W]), ("Y", court_xy[1], [0, NET_Y, COURT_L])]:
            if any(abs(value - t) < 1e-6 for t in target):
                flags.append(f"{name}_EXACT_BOUNDARY")
        flag_text = ",".join(flags) if flags else "OK"
        out.write(
            f"{frame:4d} | {player_id} | "
            f"({left[0]:.1f},{left[1]:.1f}) | ({right[0]:.1f},{right[1]:.1f}) | "
            f"({base[0]:.1f},{base[1]:.1f}) | ({uv[0]:.4f},{uv[1]:.4f}) | "
            f"{court_xy[0]:.3f} | {court_xy[1]:.3f} | {flag_text}"
        )
        rows.append({
            "frame": frame,
            "hit_player": player_id,
            "left_ankle_x": float(left[0]),
            "left_ankle_y": float(left[1]),
            "right_ankle_x": float(right[0]),
            "right_ankle_y": float(right[1]),
            "base_x": float(base[0]),
            "base_y": float(base[1]),
            "court_u": float(uv[0]),
            "court_v": float(uv[1]),
            "court_X_m": float(court_xy[0]),
            "court_Y_m": float(court_xy[1]),
            "flags": flag_text,
        })
    out.write("")
    return pd.DataFrame(rows)


def create_foot_overlays(rally_dir, court3d, poses, trajectory, hits, foot_df, out):
    video_path = rally_dir / "video.mp4"
    output_dir = rally_dir / "foot_geometry_diagnostic"
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_images = []

    for _, row in foot_df.iterrows():
        frame = int(row["frame"])
        player_id = int(row["hit_player"])
        img, _, _ = load_video_frame(video_path, frame)
        overlay = img.copy()
        draw_projected_court(overlay, court3d)

        if frame < len(trajectory):
            tr = trajectory.iloc[frame]
            vis = int(tr.get("Visibility", 1)) if not pd.isna(tr.get("Visibility", 1)) else 0
            sx = float(tr.get("X", 0)) if not pd.isna(tr.get("X", 0)) else 0
            sy = float(tr.get("Y", 0)) if not pd.isna(tr.get("Y", 0)) else 0
            if vis == 1 and sx != 0 and sy != 0:
                draw_point(overlay, (sx, sy), "shuttle", (0, 255, 255), radius=5)

        base = (row["base_x"], row["base_y"])
        color = (0, 255, 0) if player_id == 1 else (255, 128, 0)
        draw_point(overlay, base, f"foot P{player_id}", color, radius=7)
        draw_label(
            overlay,
            f"frame={frame} hit={player_id} courtXY=({row['court_X_m']:.2f},{row['court_Y_m']:.2f}) flags={row['flags']}",
            (14, 28),
            color=(255, 255, 255),
            scale=0.65,
            thickness=2,
        )
        path = output_dir / f"frame_{frame:04d}_hit{player_id}.png"
        unicode_imwrite(path, overlay)

        thumb = cv2.resize(overlay, (320, 180))
        sheet_images.append(thumb)

    if sheet_images:
        cols = 4
        rows = int(np.ceil(len(sheet_images) / cols))
        blank = np.zeros_like(sheet_images[0])
        padded = sheet_images + [blank] * (rows * cols - len(sheet_images))
        sheet_rows = []
        for r in range(rows):
            sheet_rows.append(np.hstack(padded[r * cols:(r + 1) * cols]))
        sheet = np.vstack(sheet_rows)
        sheet_path = output_dir / "contact_sheet.png"
        unicode_imwrite(sheet_path, sheet)
        out.write(f"Saved foot overlays to: {output_dir}")
        out.write(f"Saved foot contact sheet: {sheet_path}")
    out.write("")


def analyze_bottom_top_and_frame0(hits, foot_df, out):
    out.write("Bottom/top definition diagnosis")
    out.write("Source-level facts:")
    out.write("  pose.py read_player_poses() returns poses[0] = bottom player, poses[1] = top player.")
    out.write("  rally_reconstructor.py get_location(player_id, frame_id) uses poses[player_id-1].")
    out.write("  hit_detector.py comments define 1 = bottom player hits, 2 = top player hits.")
    out.write("  Court.in_court() returns 1 + (normalized_y > 0.5 + eps), so larger normalized y corresponds to the lower/bottom half in image/court homography usage.")
    out.write("Therefore, hit=1 should correspond to the player whose feet map to y > 6.7m, and hit=2 to y < 6.7m, if the court calibration and manual labels are consistent.")
    out.write("")

    bottom = foot_df[foot_df["hit_player"] == 1]
    top = foot_df[foot_df["hit_player"] == 2]
    if not bottom.empty:
        out.write(f"hit=1 bottom player court_Y range: {bottom['court_Y_m'].min():.3f} .. {bottom['court_Y_m'].max():.3f}")
    if not top.empty:
        out.write(f"hit=2 top player court_Y range: {top['court_Y_m'].min():.3f} .. {top['court_Y_m'].max():.3f}")
    out.write("")

    real_hits = hit_frames(hits)
    out.write("Artificial frame-0 shot diagnosis")
    out.write("RallyReconstructor.reconstruct() prepends (0, 3-first_hit_player) whenever the first real hit is not at frame 0.")
    if real_hits:
        first_frame, first_player = real_hits[0]
        if first_frame != 0:
            out.write(f"Here the first real hit is ({first_frame}, player {first_player}), so original reconstruct() prepends virtual hit (0, {3 - first_player}).")
            out.write("With recon_first=True, this artificial first segment from frame 0 to the first real hit is reconstructed and kept.")
            out.write("Because frame 0 is not a true hit, this segment can have weak/incorrect physical constraints and should be inspected separately.")
            out.write("For a later formal baseline, recon_first=False would mask the first segment after reconstruction, but the original code would still run that segment internally.")
        else:
            out.write("First real hit is at frame 0, so no artificial frame-0 hit is prepended.")
    out.write("")


def rank_likely_causes(foot_df, out):
    out.write("Likely cause ranking guide")
    out.write("A. court point order / calibration:")
    out.write("   Check court_geometry_diagnostic.png first. If projected court lines are flipped, warped, or off the real court, this is the highest-priority cause.")
    out.write("B. foot pixel -> court XY:")
    bad_foot = foot_df[foot_df["flags"] != "OK"]
    if bad_foot.empty:
        out.write("   The numeric foot table has no simple half-court/out-of-range flags. Still inspect foot overlays visually.")
    else:
        out.write("   The following hit frames have foot/court flags and are strong suspects:")
        out.write(bad_foot[["frame", "hit_player", "court_X_m", "court_Y_m", "flags"]].to_string(index=False))
    out.write("C. bottom/top player definition:")
    out.write("   If hit=1 feet do not map to y > 6.7m or hit=2 feet do not map to y < 6.7m, either hit player labels or court orientation are inconsistent.")
    out.write("D. artificial frame-0 shot:")
    out.write("   It can explain the first prepended segment behaving badly, but cannot by itself explain all later shots unless it contaminates chained s3d initialization.")
    out.write("E. hit frame quality:")
    out.write("   Hit-frame mistakes can damage individual shots, especially start/end priors, but very large systematic boundary-hugging usually points first to court/foot geometry.")
    out.write("F. massive reprojection error:")
    out.write("   Most likely source order: court calibration/order or foot-to-court positions, then artificial first shot/chained initialization, then individual hit-frame timing.")
    out.write("")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    args = parser.parse_args()
    rally_dir = args.rally_dir
    if not rally_dir.is_dir():
        raise FileNotFoundError(rally_dir)

    output_txt = rally_dir / "real_rally_geometry_diagnostic.txt"
    out = Tee(output_txt)
    try:
        read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Court3D = import_monotrack_geometry()
        global MONOTRACK_POSE_CLASS
        MONOTRACK_POSE_CLASS = Pose

        court_path = rally_dir / "court.out"
        trajectory_path = rally_dir / "trajectory.csv"
        hits_path = rally_dir / "hits.csv"
        pose_prefix = rally_dir / "rally"

        out.write(f"Rally geometry diagnosis for: {rally_dir}")
        out.write("")

        court_pts = read_court(str(court_path))
        corners, pole_tips = court_points_to_corners_and_poles(court_pts)
        court3d = Court3D(corners, pole_tips)
        trajectory = pd.read_csv(trajectory_path)
        hits = pd.read_csv(hits_path)
        poses = read_player_poses(str(pose_prefix))
        hit_list = hit_frames(hits)

        diagnose_court_points(court_pts, corners, pole_tips, out)
        create_court_overlay(rally_dir, court_pts, court3d, hit_list, out)
        foot_df = foot_to_court_table(court3d, poses, hits, out)
        foot_csv = rally_dir / "foot_court_xy_diagnostic.csv"
        foot_df.to_csv(foot_csv, index=False)
        out.write(f"Saved complete foot->court table CSV: {foot_csv}")
        out.write("")
        create_foot_overlays(rally_dir, court3d, poses, trajectory, hits, foot_df, out)
        analyze_bottom_top_and_frame0(hits, foot_df, out)
        rank_likely_causes(foot_df, out)
        out.write(f"Saved text diagnosis: {output_txt}")
    finally:
        out.close()


if __name__ == "__main__":
    main()
