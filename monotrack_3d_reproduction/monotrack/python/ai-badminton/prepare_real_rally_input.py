
"""
Validate one real rally input bundle for MonoTrack RallyReconstructor.

This tool does not run 3D reconstruction. It only checks that the files needed
by Court3D and RallyReconstructor can be found, parsed, and aligned.

Supported layouts:

1. MonoTrack match-style folder with one rally stem:
   rally_folder/
     court/<stem>.out
     ball_trajectory/<stem>_ball.csv or <stem>_ball_predict.csv
     poses/<stem>_player_bottom.csv
     poses/<stem>_player_top.csv
     shot/<stem>_hit.csv or <stem>_hit_predict.csv
     rally_video/<stem>.mp4 or <stem>.avi   optional, used for FPS

2. Flat single-rally folder:
   rally_folder/
     any .out court file
     any trajectory CSV containing X,Y
     *_player_bottom.csv
     *_player_top.csv
     any hit CSV containing frame,hit
     optional .mp4/.avi, fps.txt, or metadata.json
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import cv2
except Exception:
    cv2 = None

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ai_badminton.court import read_court, court_points_to_corners_and_poles
from ai_badminton.rally_reconstructor import Court3D


EXPECTED_POSE_COLUMNS = ["frame"]
for joint in [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]:
    EXPECTED_POSE_COLUMNS.extend([joint + "_x", joint + "_y"])


class CheckReport:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, msg):
        self.errors.append(msg)
        print("[ERROR]", msg)

    def warn(self, msg):
        self.warnings.append(msg)
        print("[WARN] ", msg)

    def ok(self, msg):
        print("[OK]   ", msg)


def find_one(paths, report, label, required=True):
    paths = [Path(p) for p in paths if Path(p).is_file()]
    unique = []
    seen = set()
    for p in paths:
        key = str(p.resolve())
        if key not in seen:
            unique.append(p)
            seen.add(key)
    if not unique:
        if required:
            report.error(f"Missing {label}")
        else:
            report.warn(f"Optional {label} not found")
        return None
    if len(unique) > 1:
        report.warn(f"Multiple candidates for {label}; using {unique[0]}")
        for extra in unique[1:]:
            print("        candidate:", extra)
    report.ok(f"{label}: {unique[0]}")
    return unique[0]


def infer_stem(folder, explicit_stem):
    if explicit_stem:
        return explicit_stem
    stems = []
    for subdir, suffix in [
        ("court", ".out"),
        ("poses", "_player_bottom.csv"),
        ("ball_trajectory", "_ball.csv"),
        ("shot", "_hit.csv"),
        ("rally_video", ".mp4"),
    ]:
        d = folder / subdir
        if not d.is_dir():
            continue
        for p in d.iterdir():
            name = p.name
            if suffix == ".out" and p.suffix == ".out":
                stems.append(p.stem)
            elif suffix == ".mp4" and p.suffix.lower() in [".mp4", ".avi"]:
                stems.append(p.stem)
            elif name.endswith(suffix):
                stems.append(name[: -len(suffix)])
    if stems:
        counts = {s: stems.count(s) for s in set(stems)}
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return folder.stem


def candidate_files(folder, stem, prefer_predicted):
    trajectory_names = []
    if prefer_predicted:
        trajectory_names.extend([f"{stem}_ball_predict.csv", f"{stem}_ball.csv"])
    else:
        trajectory_names.extend([f"{stem}_ball.csv", f"{stem}_ball_predict.csv"])

    hit_names = []
    if prefer_predicted:
        hit_names.extend([f"{stem}_hit_predict.csv", f"{stem}_hit.csv"])
    else:
        hit_names.extend([f"{stem}_hit.csv", f"{stem}_hit_predict.csv"])

    return {
        "court": [folder / "court" / f"{stem}.out"] + list(folder.glob("*.out")),
        "trajectory": [folder / "ball_trajectory" / n for n in trajectory_names]
        + list(folder.glob("*ball*.csv"))
        + [p for p in folder.glob("*.csv") if "player_" not in p.name and "hit" not in p.name],
        "pose_bottom": [folder / "poses" / f"{stem}_player_bottom.csv"]
        + list(folder.glob("*_player_bottom.csv")),
        "pose_top": [folder / "poses" / f"{stem}_player_top.csv"]
        + list(folder.glob("*_player_top.csv")),
        "hits": [folder / "shot" / n for n in hit_names]
        + list(folder.glob("*hit*.csv")),
        "video": [folder / "rally_video" / f"{stem}.mp4", folder / "rally_video" / f"{stem}.avi"]
        + list(folder.glob("*.mp4"))
        + list(folder.glob("*.avi")),
    }


def read_fps(folder, video_path, args, report):
    if args.fps is not None:
        report.ok(f"FPS from --fps: {args.fps}")
        return float(args.fps)

    fps_txt = folder / "fps.txt"
    if fps_txt.is_file():
        value = float(fps_txt.read_text(encoding="utf-8").strip())
        report.ok(f"FPS from fps.txt: {value}")
        return value

    metadata_json = folder / "metadata.json"
    if metadata_json.is_file():
        obj = json.loads(metadata_json.read_text(encoding="utf-8"))
        if "fps" in obj:
            report.ok(f"FPS from metadata.json: {obj['fps']}")
            return float(obj["fps"])

    if video_path is not None and cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if fps and fps > 0:
                report.ok(f"FPS from video: {fps}")
                return float(fps)
        report.warn(f"Could not read FPS from video: {video_path}")

    report.warn("FPS cannot be determined. Provide --fps, fps.txt, metadata.json, or a readable video.")
    return None


def check_court(path, report):
    try:
        pts = read_court(str(path))
        arr = np.array(pts, dtype=float)
        print("court raw points shape:", arr.shape)
        if arr.shape != (6, 2):
            report.error("Court file must contain exactly 6 lines, each with two numeric values separated by ';'")
            return None, None, None
        corners, pole_tips = court_points_to_corners_and_poles(pts)
        print("court point order expected by MonoTrack read_court output:")
        print("  pts[0], pts[1], pts[2], pts[3] are court image points")
        print("  corners passed to Court/Court3D = [pts[1], pts[2], pts[0], pts[3]]")
        print("  pole tips passed to Court3D = [pts[4], pts[5]]")
        print("  coordinate format per line = x;y")
        court3d = Court3D(corners, pole_tips)
        print("Court3D camProj shape:", court3d.camProj.shape)
        report.ok("Court3D calibration constructed successfully")
        return pts, corners, pole_tips
    except Exception as exc:
        report.error(f"Court/Court3D check failed: {exc!r}")
        traceback.print_exc()
        return None, None, None


def check_trajectory(path, report):
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        report.error(f"Cannot read trajectory CSV: {exc!r}")
        return None

    print("trajectory shape:", df.shape)
    print("trajectory columns:", list(df.columns))
    missing_xy_columns = []
    for col in ["X", "Y"]:
        if col not in df.columns:
            missing_xy_columns.append(col)
            report.error(f"Trajectory CSV must contain column {col}")
    if missing_xy_columns:
        return df

    if "Frame" in df.columns:
        frames = df["Frame"].to_numpy()
        print("trajectory Frame min/max:", np.nanmin(frames), np.nanmax(frames))
        if len(frames) and frames[0] == 0:
            report.ok("Trajectory Frame appears 0-based")
        elif len(frames) and frames[0] == 1:
            report.warn("Trajectory Frame appears 1-based, but RallyReconstructor indexes arrays as 0-based")
        if len(frames) > 1 and not np.all(np.diff(frames) == 1):
            report.warn("Trajectory Frame column is not consecutive by 1")
    else:
        report.warn("Trajectory CSV has no Frame column; row index will be treated as 0-based frame index")

    if "Visibility" in df.columns:
        print("trajectory Visibility counts:")
        print(df["Visibility"].value_counts(dropna=False).to_string())
    else:
        report.warn("Trajectory CSV has no Visibility column; MonoTrack Trajectory only requires X/Y")

    missing = ((df["X"] == 0) | (df["Y"] == 0) | df["X"].isna() | df["Y"].isna()).sum()
    print("trajectory missing-like detections (X/Y zero or NaN):", int(missing))
    print("MonoTrack Trajectory(interp=True) treats X==0 and Y==0 rows as missing and interpolates X/Y.")
    return df


def check_pose(path, label, report):
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        report.error(f"Cannot read {label} pose CSV: {exc!r}")
        return None

    print(f"{label} pose shape:", df.shape)
    print(f"{label} pose columns:", list(df.columns))
    if "frame" not in df.columns:
        report.error(f"{label} pose CSV must contain a frame column because read_player_poses drops it")
    missing_cols = [c for c in EXPECTED_POSE_COLUMNS if c not in df.columns]
    if missing_cols:
        report.error(f"{label} pose CSV missing columns: {missing_cols}")
    after_drop_cols = [c for c in df.columns if c != "frame"]
    if len(after_drop_cols) != 34:
        report.error(f"{label} pose CSV must have 34 keypoint coordinate columns after frame is dropped; got {len(after_drop_cols)}")

    if "frame" in df.columns:
        frames = df["frame"].to_numpy()
        print(f"{label} pose frame min/max:", np.nanmin(frames), np.nanmax(frames))
        if len(frames) and frames[0] == 0:
            report.ok(f"{label} pose frame appears 0-based")
        elif len(frames) and frames[0] == 1:
            report.warn(f"{label} pose frame appears 1-based; RallyReconstructor uses row index as 0-based")
        if len(frames) > 1 and not np.all(np.diff(frames) == 1):
            report.warn(f"{label} pose frame column is not consecutive by 1")

    ankle_cols = ["left_ankle_x", "left_ankle_y", "right_ankle_x", "right_ankle_y"]
    if all(c in df.columns for c in ankle_cols):
        ankle_valid = df[ankle_cols].replace(0, np.nan).dropna(how="all").shape[0]
        print(f"{label} pose rows with at least one non-zero ankle value:", ankle_valid)
        if ankle_valid == 0:
            report.warn(f"{label} pose has no usable ankle positions; RallyReconstructor needs Pose.get_base()")
    return df


def check_hits(path, n_frames, report):
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        report.error(f"Cannot read hit CSV: {exc!r}")
        return None

    print("hits shape:", df.shape)
    print("hits columns:", list(df.columns))
    for col in ["frame", "hit"]:
        if col not in df.columns:
            report.error(f"Hit CSV must contain column {col}")
    if "hit" not in df.columns:
        return df

    bad_hit_values = sorted(set(df["hit"].dropna()) - {0, 1, 2})
    if bad_hit_values:
        report.error(f"Hit values must be 0, 1, or 2; found {bad_hit_values}")

    hit_frames_by_row = [i for i, value in enumerate(df["hit"].tolist()) if value > 0]
    print("detected hit row indices:", hit_frames_by_row)
    if "frame" in df.columns:
        print("detected hit frame column values:", df.loc[df["hit"] > 0, "frame"].tolist())
        if not (df["frame"].to_numpy() == np.arange(len(df))).all():
            report.warn("Hit frame column differs from row index. RallyReconstructor uses row index through enumerate(hits.hit).")

    print("hit value meaning: 1 = bottom player, 2 = top player, 0 = no hit")
    if len(hit_frames_by_row) < 2:
        report.error("Need at least two hit rows to define one shot segment")
    else:
        print("shot count from hit rows:", len(hit_frames_by_row) - 1)

    if n_frames is not None:
        out_of_range = [f for f in hit_frames_by_row if f < 0 or f >= n_frames]
        if out_of_range:
            report.error(f"Hit row indices out of trajectory range 0..{n_frames - 1}: {out_of_range}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_folder", type=Path)
    parser.add_argument("--stem", help="Rally/video stem, e.g. 1_02_00")
    parser.add_argument("--fps", type=float, help="FPS if no video/fps metadata is available")
    parser.add_argument("--predicted", action="store_true", help="Prefer *_predict.csv files")
    args = parser.parse_args()

    report = CheckReport()
    folder = args.rally_folder
    if not folder.is_dir():
        report.error(f"Input folder does not exist or is not a directory: {folder}")
        sys.exit(2)

    stem = infer_stem(folder, args.stem)
    print("rally folder:", folder)
    print("inferred stem:", stem)

    candidates = candidate_files(folder, stem, args.predicted)
    court_path = find_one(candidates["court"], report, "court file")
    trajectory_path = find_one(candidates["trajectory"], report, "trajectory CSV")
    bottom_pose_path = find_one(candidates["pose_bottom"], report, "bottom pose CSV")
    top_pose_path = find_one(candidates["pose_top"], report, "top pose CSV")
    hits_path = find_one(candidates["hits"], report, "hit CSV")
    video_path = find_one(candidates["video"], report, "video file for FPS", required=False)

    print()
    fps = read_fps(folder, video_path, args, report)

    print()
    if court_path:
        check_court(court_path, report)

    print()
    trajectory = check_trajectory(trajectory_path, report) if trajectory_path else None
    n_frames = len(trajectory) if trajectory is not None else None

    print()
    bottom_pose = check_pose(bottom_pose_path, "bottom", report) if bottom_pose_path else None
    top_pose = check_pose(top_pose_path, "top", report) if top_pose_path else None

    print()
    hits = check_hits(hits_path, n_frames, report) if hits_path else None

    print()
    print("Cross-file frame alignment:")
    lengths = {}
    if trajectory is not None:
        lengths["trajectory"] = len(trajectory)
    if bottom_pose is not None:
        lengths["bottom_pose"] = len(bottom_pose)
    if top_pose is not None:
        lengths["top_pose"] = len(top_pose)
    if hits is not None:
        lengths["hits"] = len(hits)
    for key, value in lengths.items():
        print(f"  {key}: {value}")
    if lengths and len(set(lengths.values())) != 1:
        report.warn("Input lengths differ. This may be valid only if all hit frames fit within every row-indexed input.")
    if fps is None:
        report.warn("FPS is missing; reconstruction will require an fps value.")

    print()
    print("Summary:")
    print("  errors:", len(report.errors))
    print("  warnings:", len(report.warnings))
    if report.errors:
        print("Input bundle is NOT ready for RallyReconstructor.")
        sys.exit(1)
    print("Input bundle passed structural checks for RallyReconstructor.")
    print("This script intentionally did not run 3D reconstruction.")


if __name__ == "__main__":
    main()
