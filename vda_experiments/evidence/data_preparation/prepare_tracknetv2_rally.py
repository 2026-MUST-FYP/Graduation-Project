
"""
Prepare a TrackNetV2 rally video + *_ball.csv as a MonoTrack real-rally input folder.

This script does not run TrackNet, MMPose, HitNet, TensorFlow, CUDA, or 3D reconstruction.
It only converts the shuttle trajectory annotation and creates manual-label templates
for the remaining inputs required by RallyReconstructor.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import cv2
except Exception:
    cv2 = None


COCO_JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

TRAJECTORY_COLUMNS = ["Frame", "Visibility", "X", "Y", "Time"]


class ValidationError(Exception):
    pass


def read_video_metadata(video_path):
    if cv2 is None:
        raise ValidationError("OpenCV/cv2 is not available; cannot read video FPS")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValidationError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0:
        raise ValidationError(f"Video FPS is invalid: {fps}")
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
    }


def normalize_tracknet_ball_csv(ball_csv, fps, video_frame_count=None):
    raw = pd.read_csv(ball_csv)
    missing_columns = [c for c in ["Frame", "Visibility", "X", "Y"] if c not in raw.columns]
    if missing_columns:
        raise ValidationError(f"TrackNetV2 ball CSV is missing required columns: {missing_columns}")

    df = raw.copy()
    df["Frame"] = pd.to_numeric(df["Frame"], errors="coerce")
    if df["Frame"].isna().any():
        raise ValidationError("Frame column contains non-numeric values")
    df["Frame"] = df["Frame"].astype(int)

    min_frame = int(df["Frame"].min())
    if min_frame == 1:
        print("[WARN] Frame appears to be 1-based. Converting Frame to 0-based for MonoTrack row-index alignment.")
        df["Frame"] = df["Frame"] - 1
    elif min_frame != 0:
        print(f"[WARN] Frame starts at {min_frame}, not 0. Keeping values but reindexing rows from 0..max Frame.")

    for col in ["Visibility", "X", "Y"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Time" not in df.columns:
        df["Time"] = df["Frame"] / float(fps)
    else:
        df["Time"] = pd.to_numeric(df["Time"], errors="coerce")
        missing_time = df["Time"].isna()
        if missing_time.any():
            df.loc[missing_time, "Time"] = df.loc[missing_time, "Frame"] / float(fps)

    max_frame_in_csv = int(df["Frame"].max())
    max_frame = max_frame_in_csv
    if video_frame_count is not None and video_frame_count > 0:
        if abs(video_frame_count - len(df)) > 2:
            print(f"[WARN] video frame count = {video_frame_count}, CSV rows = {len(df)}")
        max_frame = max(max_frame, video_frame_count - 1)

    # Preserve real X/Y annotations on rows that exist. Add only missing frame rows as invisible 0,0.
    full = pd.DataFrame({"Frame": np.arange(max_frame + 1, dtype=int)})
    df = df.drop_duplicates(subset=["Frame"], keep="first")
    out = full.merge(df[["Frame", "Visibility", "X", "Y", "Time"]], on="Frame", how="left")

    out["Visibility"] = out["Visibility"].fillna(0).astype(int)
    out["X"] = out["X"].fillna(0)
    out["Y"] = out["Y"].fillna(0)
    out["Time"] = out["Time"].fillna(out["Frame"] / float(fps))

    invisible = out["Visibility"] == 0
    nan_xy = out["X"].isna() | out["Y"].isna()
    out.loc[invisible | nan_xy, ["X", "Y"]] = 0

    # Keep only the standard columns and make frame rows exactly match row indices.
    out = out[TRAJECTORY_COLUMNS]
    if not np.array_equal(out["Frame"].to_numpy(), np.arange(len(out))):
        raise ValidationError("Internal error: output Frame column is not aligned with row index")
    return out


def write_pose_template(path, n_frames):
    columns = ["frame"]
    for joint in COCO_JOINTS:
        columns.extend([joint + "_x", joint + "_y"])
    rows = []
    for frame in range(n_frames):
        rows.append([frame] + [""] * 34)
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def write_hits_template(path, n_frames):
    pd.DataFrame({"frame": list(range(n_frames)), "hit": [0] * n_frames}).to_csv(path, index=False)


def write_court_template(path):
    text = """# Create court.out manually with exactly 6 lines and no comments.
# Each line must be: x;y
# Point order:
# 1. lower baseline x left sideline
# 2. lower baseline x right sideline
# 3. upper baseline x left sideline
# 4. upper baseline x right sideline
# 5. left net pole top / left net-pole intersection with top of net
# 6. right net pole top / right net-pole intersection with top of net
#
# Example shape only; replace with real image pixel coordinates and save as court.out:
# 100.0;700.0
# 900.0;700.0
# 250.0;120.0
# 760.0;120.0
# 330.0;360.0
# 700.0;360.0
"""
    path.write_text(text, encoding="utf-8")


def copy_or_record_video(video_path, output_dir, copy_video):
    suffix = video_path.suffix.lower()
    target = output_dir / ("video" + suffix)
    if copy_video:
        shutil.copy2(video_path, target)
        return target
    pointer = output_dir / "video_source.txt"
    pointer.write_text(str(video_path.resolve()), encoding="utf-8")
    return None


def maybe_run_checker(output_dir, fps, run_check):
    if not run_check:
        return
    checker = Path(__file__).resolve().parent / "prepare_real_rally_input.py"
    if not checker.is_file():
        print("[WARN] prepare_real_rally_input.py not found; skipping structural check")
        return
    cmd = [sys.executable, str(checker), str(output_dir), "--fps", str(fps)]
    print()
    print("Running structural checker:")
    print(" ".join(str(x) for x in cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("[WARN] Structural checker reported that the folder is not ready yet.")
        print("       This is expected before you manually create court.out and fill hits/ankles.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path, help="TrackNetV2 rally video, e.g. .../rally_video/1_02_00.mp4")
    parser.add_argument("ball_csv", type=Path, help="TrackNetV2 shuttle annotation, e.g. .../ball_trajectory/1_02_00_ball.csv")
    parser.add_argument("output_dir", type=Path, help="Output real-rally folder, e.g. real_rally_001")
    parser.add_argument("--no-copy-video", action="store_true", help="Do not copy video; write original path to video_source.txt instead")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting files in the output folder")
    parser.add_argument("--skip-check", action="store_true", help="Do not call prepare_real_rally_input.py after writing templates")
    args = parser.parse_args()

    video_path = args.video
    ball_csv = args.ball_csv
    output_dir = args.output_dir

    if not video_path.is_file():
        raise ValidationError(f"Video does not exist: {video_path}")
    if not ball_csv.is_file():
        raise ValidationError(f"Ball CSV does not exist: {ball_csv}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise ValidationError(f"Output directory is not empty: {output_dir}. Use --overwrite if intended.")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = read_video_metadata(video_path)
    fps = metadata["fps"]
    print("Video metadata:", metadata)

    trajectory = normalize_tracknet_ball_csv(ball_csv, fps, metadata["frame_count"])
    n_frames = len(trajectory)
    print("Converted trajectory shape:", trajectory.shape)
    print("Visible shuttle frames:", int((trajectory["Visibility"] > 0).sum()))
    print("Missing shuttle frames:", int((trajectory["Visibility"] == 0).sum()))

    video_target = copy_or_record_video(video_path, output_dir, copy_video=not args.no_copy_video)
    if video_target is not None:
        print("Wrote video copy:", video_target)
    else:
        print("Wrote video source pointer:", output_dir / "video_source.txt")

    trajectory_path = output_dir / "trajectory.csv"
    trajectory.to_csv(trajectory_path, index=False)
    print("Wrote trajectory:", trajectory_path)

    fps_path = output_dir / "fps.txt"
    fps_path.write_text(f"{fps}\n", encoding="utf-8")
    print("Wrote FPS:", fps_path)

    hits_path = output_dir / "hits.csv"
    write_hits_template(hits_path, n_frames)
    print("Wrote hit template:", hits_path)

    bottom_pose = output_dir / "rally_player_bottom.csv"
    top_pose = output_dir / "rally_player_top.csv"
    write_pose_template(bottom_pose, n_frames)
    write_pose_template(top_pose, n_frames)
    print("Wrote pose templates:", bottom_pose, top_pose)

    court_template = output_dir / "court.out.template.txt"
    write_court_template(court_template)
    print("Wrote court template instructions:", court_template)
    print("[TODO] Manually create court.out with 6 real image points. The script intentionally did not fake it.")
    print("[TODO] Fill hits.csv hit values at real contact frames: 1=bottom player, 2=top player.")
    print("[TODO] Fill left/right ankle x/y in both pose CSVs at least at hit frames used in hits.csv.")

    manifest = {
        "source_video": str(video_path.resolve()),
        "source_ball_csv": str(ball_csv.resolve()),
        "video_copied_to": str(video_target) if video_target is not None else None,
        "fps": fps,
        "video_metadata": metadata,
        "n_frames": n_frames,
        "outputs": {
            "trajectory": str(trajectory_path),
            "fps": str(fps_path),
            "hits": str(hits_path),
            "bottom_pose": str(bottom_pose),
            "top_pose": str(top_pose),
            "court_template": str(court_template),
        },
        "manual_steps_remaining": [
            "Create court.out with six x;y points",
            "Fill hits.csv with true hit frames and player ids",
            "Fill pose ankle coordinates at hit frames for bottom/top players",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote manifest:", manifest_path)

    maybe_run_checker(output_dir, fps, run_check=not args.skip_check)


if __name__ == "__main__":
    try:
        main()
    except ValidationError as exc:
        print("[ERROR]", exc)
        sys.exit(2)
