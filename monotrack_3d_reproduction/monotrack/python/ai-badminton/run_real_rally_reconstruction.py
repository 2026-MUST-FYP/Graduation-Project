
"""
Run the original public MonoTrack RallyReconstructor baseline on one prepared real rally.

This script does not modify MonoTrack source code or any manual annotation input file.
It directly calls:
    RallyReconstructor(...).reconstruct(...)

It does not apply the synthetic ablation fixes:
  - no reprojection time-alignment fix
  - no symmetric start prior
  - no optimizer/bounds/loss changes
"""

import argparse
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2.0
RECON_FIRST = False
OUTPUT_SUFFIX = "baseline_aligned"
DEFAULT_RALLY_DIR = Path(
    r"D:\??\????\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001"
)


def import_monotrack_readers():
    from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.pose import read_player_poses
    from ai_badminton.trajectory import Trajectory
    from ai_badminton.rally_reconstructor import Court3D

    return read_court, court_points_to_corners_and_poles, read_player_poses, Trajectory, Court3D


def import_rally_reconstructor():
    from ai_badminton.rally_reconstructor import RallyReconstructor

    return RallyReconstructor


def read_fps(rally_dir):
    fps_path = rally_dir / "fps.txt"
    if not fps_path.is_file():
        raise FileNotFoundError(f"Missing fps.txt: {fps_path}")
    return float(fps_path.read_text(encoding="utf-8").strip())


def read_inputs(rally_dir):
    read_court, court_points_to_corners_and_poles, read_player_poses, Trajectory, Court3D = import_monotrack_readers()

    court_path = rally_dir / "court.out"
    trajectory_path = rally_dir / "trajectory.csv"
    hits_path = rally_dir / "hits.csv"
    pose_prefix = rally_dir / "rally"

    fps = read_fps(rally_dir)

    court_pts = read_court(str(court_path))
    court_corners, pole_tips = court_points_to_corners_and_poles(court_pts)
    court3d = Court3D(court_corners, pole_tips)

    poses = read_player_poses(str(pose_prefix))
    trajectory = Trajectory(str(trajectory_path), interp=True)
    raw_trajectory = pd.read_csv(trajectory_path)
    hits = pd.read_csv(hits_path)

    return {
        "fps": fps,
        "court3d": court3d,
        "poses": poses,
        "trajectory": trajectory,
        "raw_trajectory": raw_trajectory,
        "hits": hits,
        "court_path": court_path,
        "trajectory_path": trajectory_path,
        "hits_path": hits_path,
    }


def get_real_hit_frames(hits):
    return [(i, int(x)) for i, x in enumerate(hits.hit.tolist()) if int(x) > 0]


def get_source_hit_frames(hits):
    """Replicate the original RallyReconstructor.reconstruct() hit-frame list exactly.

    The public source always prepends a virtual frame-0 hit when the first real hit
    is not at frame 0, regardless of recon_first. recon_first only decides whether
    the first segment is kept or overwritten with -1 after reconstruction.
    """
    hit_frame = get_real_hit_frames(hits)
    if not hit_frame:
        return []
    if hit_frame[0][0] != 0:
        hit_frame = [(0, 3 - hit_frame[0][1])] + hit_frame
    return hit_frame


def build_source_frame_map(hits):
    """
    Replicate reconstruct() concatenation frame alignment before any filtering.

    The original source appends traj[:-1] for each consecutive pair in hit_frame.
    Because it always prepends frame 0 when the first real hit is later than 0,
    row i of the returned all_traj corresponds directly to original video frame i
    for the continuous range 0..last_hit_frame-1.
    """
    source_hits = get_source_hit_frames(hits)
    rows = []
    row_idx = 0
    for source_segment_index, (st, en) in enumerate(zip(source_hits, source_hits[1:])):
        start_frame, hitting_player = st
        end_frame, receiving_player = en
        for frame in range(start_frame, end_frame):
            rows.append(
                {
                    "row": row_idx,
                    "frame": frame,
                    "source_segment_index": source_segment_index,
                    "source_start_frame": start_frame,
                    "source_end_frame": end_frame,
                    "hitting_player": int(hitting_player),
                    "receiving_player": int(receiving_player),
                    "is_virtual_initial_segment": source_segment_index == 0 and start_frame == 0 and get_real_hit_frames(hits)[0][0] != 0,
                }
            )
            row_idx += 1
    return pd.DataFrame(rows), source_hits


def build_real_shot_alignment(hits):
    """
    Build the analysis/export frame map for real annotated shots only.

    With recon_first=False the raw reconstruct() result still has placeholder rows
    for frame 0..first_real_hit-1. Those rows must not be shifted onto real shots.
    For this rally we therefore use raw rows 29..452 and map each row to the same
    video frame number.
    """
    real_hits = get_real_hit_frames(hits)
    source_frame_map, source_hits = build_source_frame_map(hits)
    if len(real_hits) < 2:
        return source_frame_map.iloc[0:0].copy(), [], source_hits, source_frame_map

    first_real_frame = real_hits[0][0]
    last_real_hit_frame = real_hits[-1][0]
    frame_map = source_frame_map[
        (source_frame_map["frame"] >= first_real_frame) &
        (source_frame_map["frame"] < last_real_hit_frame)
    ].copy().reset_index(drop=True)

    shot_segments = []
    for shot_index, (st, en) in enumerate(zip(real_hits, real_hits[1:])):
        start_frame, hitting_player = st
        end_frame, receiving_player = en
        shot_segments.append(
            {
                "shot_index": shot_index,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "hitting_player": int(hitting_player),
                "receiving_player": int(receiving_player),
                "frame_count": max(0, end_frame - start_frame),
                "row_start": start_frame,
                "row_end_exclusive": end_frame,
                "is_prepended_initial_segment": False,
            }
        )

    # Replace source segment numbering with real-shot numbering for exported rows.
    frame_to_shot = {}
    for seg in shot_segments:
        for frame in range(seg["start_frame"], seg["end_frame"]):
            frame_to_shot[frame] = seg["shot_index"]
    frame_map["shot_index"] = frame_map["frame"].map(frame_to_shot).astype(int)
    frame_map["start_frame"] = frame_map["shot_index"].map({s["shot_index"]: s["start_frame"] for s in shot_segments}).astype(int)
    frame_map["end_frame"] = frame_map["shot_index"].map({s["shot_index"]: s["end_frame"] for s in shot_segments}).astype(int)

    return frame_map, shot_segments, source_hits, source_frame_map

def print_input_summary(data):
    fps = data["fps"]
    raw = data["raw_trajectory"]
    hits = data["hits"]
    court3d = data["court3d"]

    if "Visibility" in raw.columns:
        visible = int((raw["Visibility"] == 1).sum())
        missing = int((raw["Visibility"] != 1).sum())
    else:
        visible = int(((raw["X"] != 0) & (raw["Y"] != 0)).sum())
        missing = len(raw) - visible

    real_hits = get_real_hit_frames(hits)
    source_hits = get_source_hit_frames(hits)

    print("Input summary")
    print("rally fps:", fps)
    print("trajectory frame count:", len(raw))
    print("trajectory visible frame count:", visible)
    print("trajectory missing frame count:", missing)
    print("real hit frames and players:", real_hits)
    print("real shot segment count:", max(0, len(real_hits) - 1))
    print("recon_first:", RECON_FIRST)
    print("MonoTrack source hit frames after unconditional prepending:", source_hits)
    print("MonoTrack source segment count:", max(0, len(source_hits) - 1))
    print("analysis/export uses real shots only:", real_hits)
    print("analysis/export real shot segment count:", max(0, len(real_hits) - 1))
    print("Court3D calibration successful:", isinstance(court3d.camProj, np.ndarray), "camProj shape:", court3d.camProj.shape)


def run_original_baseline(data):
    RallyReconstructor = import_rally_reconstructor()

    print()
    print("Running original public MonoTrack baseline:")
    print(f"  RallyReconstructor(...).reconstruct(fps, recon_first={RECON_FIRST})")
    reconstructor = RallyReconstructor(
        data["court3d"],
        data["poses"],
        data["trajectory"],
        data["hits"],
    )
    return reconstructor.reconstruct(data["fps"], recon_first=RECON_FIRST)


def attach_alignment(results, frame_map):
    if results.ndim != 2 or results.shape[1] != 3:
        raise ValueError(f"Unexpected reconstruction result shape: {results.shape}")
    if frame_map.empty:
        aligned = frame_map.copy()
        aligned["X"] = []
        aligned["Y"] = []
        aligned["Z"] = []
        return aligned
    max_row = int(frame_map["row"].max())
    if max_row >= results.shape[0]:
        raise ValueError(
            f"Frame map needs raw result row {max_row}, but reconstruct() returned only {results.shape[0]} rows"
        )
    aligned = frame_map.copy().reset_index(drop=True)
    raw_rows = aligned["row"].to_numpy(dtype=int)
    aligned["X"] = results[raw_rows, 0]
    aligned["Y"] = results[raw_rows, 1]
    aligned["Z"] = results[raw_rows, 2]
    return aligned


def point_crosses_net(y_values):
    if len(y_values) == 0:
        return False
    return np.nanmin(y_values) <= NET_Y <= np.nanmax(y_values)


def court_boundary_violation(xyz):
    if xyz.size == 0:
        return False
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return bool(
        np.any(x < 0) or np.any(x > COURT_W) or
        np.any(y < 0) or np.any(y > COURT_L) or
        np.any(z < -0.5) or np.any(z > 12.0)
    )


def shot_diagnostics(aligned, shot_segments):
    print()
    print("Shot diagnostics")
    diagnostics = []
    for seg in shot_segments:
        shot_index = seg["shot_index"]
        sdf = aligned[aligned["shot_index"] == shot_index]
        xyz = sdf[["X", "Y", "Z"]].to_numpy(dtype=float) if not sdf.empty else np.empty((0, 3))
        has_nan = bool(np.isnan(xyz).any()) if xyz.size else False
        has_inf = bool(np.isinf(xyz).any()) if xyz.size else False
        violation = court_boundary_violation(xyz)
        crosses = point_crosses_net(xyz[:, 1]) if xyz.size else False

        if xyz.size:
            start_xyz = xyz[0]
            end_xyz = xyz[-1]
            max_z = float(np.nanmax(xyz[:, 2]))
            min_z = float(np.nanmin(xyz[:, 2]))
            min_x = float(np.nanmin(xyz[:, 0]))
            max_x = float(np.nanmax(xyz[:, 0]))
            min_y = float(np.nanmin(xyz[:, 1]))
            max_y = float(np.nanmax(xyz[:, 1]))
        else:
            start_xyz = end_xyz = np.array([np.nan, np.nan, np.nan])
            max_z = min_z = min_x = max_x = min_y = max_y = np.nan

        row = {
            **seg,
            "reconstructed_frame_count": len(sdf),
            "start_X": float(start_xyz[0]),
            "start_Y": float(start_xyz[1]),
            "start_Z": float(start_xyz[2]),
            "end_X": float(end_xyz[0]),
            "end_Y": float(end_xyz[1]),
            "end_Z": float(end_xyz[2]),
            "max_Z": max_z,
            "min_Z": min_z,
            "min_X": min_x,
            "max_X": max_x,
            "min_Y": min_y,
            "max_Y": max_y,
            "crosses_net_y_6_7": crosses,
            "has_nan": has_nan,
            "has_inf": has_inf,
            "court_boundary_violation": violation,
        }
        diagnostics.append(row)

        print()
        print(f"shot {shot_index}")
        print("  start frame:", seg["start_frame"], "end frame:", seg["end_frame"])
        print("  hitting player:", seg["hitting_player"], "receiving player:", seg["receiving_player"])
        print("  frame count:", seg["frame_count"], "reconstructed rows:", len(sdf))
        print("  reconstructed start XYZ:", start_xyz)
        print("  reconstructed end XYZ:", end_xyz)
        print("  max Z:", max_z, "min Z:", min_z)
        print("  min X / max X:", min_x, max_x)
        print("  min Y / max Y:", min_y, max_y)
        print("  crosses y = 6.7 m net plane:", crosses)
        print("  has NaN:", has_nan, "has inf:", has_inf)
        print("  obvious court-boundary violation:", violation)
    return pd.DataFrame(diagnostics)


def valid_observation(raw, frame):
    if frame < 0 or frame >= len(raw):
        return False
    row = raw.iloc[frame]
    x = row.get("X", np.nan)
    y = row.get("Y", np.nan)
    visibility = row.get("Visibility", 1)
    if pd.isna(x) or pd.isna(y):
        return False
    if int(visibility) != 1:
        return False
    if float(x) == 0 or float(y) == 0:
        return False
    return True


def compute_reprojection(court3d, raw, aligned):
    rows = []
    for _, row in aligned.iterrows():
        frame = int(row["frame"])
        xyz = np.array([row["X"], row["Y"], row["Z"]], dtype=float)
        try:
            uv = court3d.project_uv(xyz)
            reproj_x, reproj_y = float(uv[0]), float(uv[1])
        except Exception:
            reproj_x, reproj_y = np.nan, np.nan

        if valid_observation(raw, frame):
            observed_x = float(raw.at[frame, "X"])
            observed_y = float(raw.at[frame, "Y"])
            err = math.sqrt((reproj_x - observed_x) ** 2 + (reproj_y - observed_y) ** 2)
        else:
            observed_x = np.nan
            observed_y = np.nan
            err = np.nan

        rows.append(
            {
                "frame": frame,
                "shot_index": int(row["shot_index"]),
                "observed_X": observed_x,
                "observed_Y": observed_y,
                "reprojected_X": reproj_x,
                "reprojected_Y": reproj_y,
                "reprojection_error_px": err,
            }
        )
    return pd.DataFrame(rows)


def print_reprojection_summary(reproj):
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    print()
    print("2D reprojection diagnostics")
    if valid.empty:
        print("No valid shuttle observations overlap reconstructed frames.")
        return None
    overall = {
        "mean": float(valid["reprojection_error_px"].mean()),
        "median": float(valid["reprojection_error_px"].median()),
        "max": float(valid["reprojection_error_px"].max()),
    }
    print("overall mean reprojection error:", overall["mean"], "px")
    print("overall median reprojection error:", overall["median"], "px")
    print("overall max reprojection error:", overall["max"], "px")
    print()
    print("Per-shot reprojection diagnostics")
    per_shot = []
    for shot_index, sdf in valid.groupby("shot_index"):
        row = {
            "shot_index": int(shot_index),
            "mean_reprojection_error_px": float(sdf["reprojection_error_px"].mean()),
            "median_reprojection_error_px": float(sdf["reprojection_error_px"].median()),
            "max_reprojection_error_px": float(sdf["reprojection_error_px"].max()),
            "valid_observation_count": int(len(sdf)),
        }
        per_shot.append(row)
        print(
            f"shot {row['shot_index']}: "
            f"mean={row['mean_reprojection_error_px']:.3f}px, "
            f"median={row['median_reprojection_error_px']:.3f}px, "
            f"max={row['max_reprojection_error_px']:.3f}px, "
            f"valid_obs={row['valid_observation_count']}"
        )
    return overall, pd.DataFrame(per_shot)


def save_3d_csv(aligned, output_path):
    cols = ["frame", "shot_index", "hitting_player", "X", "Y", "Z"]
    aligned[cols].to_csv(output_path, index=False)
    print("Saved 3D baseline CSV:", output_path)


def save_reprojection_csv(reproj, output_path):
    cols = ["frame", "observed_X", "observed_Y", "reprojected_X", "reprojected_Y", "reprojection_error_px"]
    reproj[cols].to_csv(output_path, index=False)
    print("Saved reprojection baseline CSV:", output_path)


def make_plots(rally_dir, aligned, reproj, real_hit_frames, output_suffix=OUTPUT_SUFFIX):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print("[WARN] matplotlib unavailable; skipping plots:", repr(exc))
        return

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for shot_index, sdf in aligned.groupby("shot_index"):
        ax.plot(sdf["X"], sdf["Y"], sdf["Z"], label=f"shot {shot_index}")
    boundary = np.array([[0, 0, 0], [COURT_W, 0, 0], [COURT_W, COURT_L, 0], [0, COURT_L, 0], [0, 0, 0]])
    ax.plot(boundary[:, 0], boundary[:, 1], boundary[:, 2], "k-", linewidth=2, label="court boundary")
    ax.plot([0, COURT_W], [NET_Y, NET_Y], [1.55, 1.55], "g-", linewidth=2, label="net top")
    ax.plot([0, COURT_W], [NET_Y, NET_Y], [0, 0], "g--", linewidth=1, label="net plane base")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_xlim(0, COURT_W)
    ax.set_ylim(0, COURT_L)
    zmax = aligned["Z"].replace([np.inf, -np.inf], np.nan).max()
    ax.set_zlim(bottom=0, top=max(3.0, float(zmax) if np.isfinite(zmax) else 3.0))
    ax.set_title(f"MonoTrack {output_suffix} reconstructed 3D trajectory")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    output_3d = rally_dir / f"reconstructed_3d_{output_suffix}.png"
    fig.savefig(output_3d, dpi=180)
    plt.close(fig)
    print("Saved 3D plot:", output_3d)

    fig, ax = plt.subplots(figsize=(11, 4))
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    ax.plot(valid["frame"], valid["reprojection_error_px"], marker=".", linewidth=1)
    for frame, _player in real_hit_frames:
        ax.axvline(frame, color="r", alpha=0.25, linewidth=1)
    ax.set_xlabel("frame")
    ax.set_ylabel("reprojection error (px)")
    ax.set_title(f"MonoTrack {output_suffix} 2D reprojection error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_reproj = rally_dir / f"reprojection_error_{output_suffix}.png"
    fig.savefig(output_reproj, dpi=180)
    plt.close(fig)
    print("Saved reprojection error plot:", output_reproj)


def final_summary(shot_diag, reproj_summary, aligned):
    print()
    print("Final summary")
    total_shots = int(len(shot_diag))
    failed_shots = int((shot_diag["reconstructed_frame_count"] == 0).sum()) if not shot_diag.empty else 0
    successful_shots = total_shots - failed_shots
    print("total shots:", total_shots)
    print("successful shots:", successful_shots)
    print("failed shots:", failed_shots)
    print("reconstructed frame count:", len(aligned))

    if reproj_summary is not None:
        overall, per_shot = reproj_summary
        print("overall mean reprojection error:", overall["mean"], "px")
        print("overall median reprojection error:", overall["median"], "px")
        print("overall max reprojection error:", overall["max"], "px")
        if not per_shot.empty:
            worst = per_shot.sort_values("max_reprojection_error_px", ascending=False).head(5)
            print("shots with largest reprojection max error:")
            print(worst.to_string(index=False))

    unreasonable = shot_diag[
        shot_diag["has_nan"] |
        shot_diag["has_inf"] |
        shot_diag["court_boundary_violation"] |
        (shot_diag["max_Z"] > 8.0) |
        (shot_diag["min_Z"] < -0.5)
    ] if not shot_diag.empty else pd.DataFrame()
    print("shots with obvious unreasonable 3D trajectory:")
    if unreasonable.empty:
        print("  none flagged by simple diagnostics")
    else:
        cols = ["shot_index", "start_frame", "end_frame", "has_nan", "has_inf", "court_boundary_violation", "min_Z", "max_Z"]
        print(unreasonable[cols].to_string(index=False))

    any_nan = bool(aligned[["X", "Y", "Z"]].isna().any().any())
    any_inf = bool(np.isinf(aligned[["X", "Y", "Z"]].to_numpy(dtype=float)).any())
    any_violation = bool(shot_diag["court_boundary_violation"].any()) if not shot_diag.empty else False
    print("exists NaN:", any_nan)
    print("exists inf:", any_inf)
    print("exists obvious court-boundary violation:", any_violation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    args = parser.parse_args()
    rally_dir = args.rally_dir
    if not rally_dir.is_dir():
        raise FileNotFoundError(f"Rally directory does not exist: {rally_dir}")

    data = read_inputs(rally_dir)
    print_input_summary(data)

    frame_map, shot_segments, source_hits, source_frame_map = build_real_shot_alignment(data["hits"])
    print()
    print("Frame alignment derived from original reconstruct() logic")
    print("source hit frames used internally by MonoTrack:", source_hits)
    print("expected raw reconstruct() rows from source hit-frame ranges:", len(source_frame_map))
    if len(source_frame_map):
        print("raw reconstruct() frame range:", int(source_frame_map["frame"].min()), "to", int(source_frame_map["frame"].max()))
    print("analysis/export frame rows:", len(frame_map))
    if len(frame_map):
        print("analysis/export frame range:", int(frame_map["frame"].min()), "to", int(frame_map["frame"].max()))
        print("analysis/export raw result row range:", int(frame_map["row"].min()), "to", int(frame_map["row"].max()))
    else:
        print("analysis/export frame range: empty")
    print("No padding, copying, truncating to first N rows, or interpolation will be used.")

    try:
        results = run_original_baseline(data)
    except Exception as exc:
        print()
        print("Original RallyReconstructor.reconstruct() failed.")
        print("No annotations or MonoTrack source files were modified.")
        print("Exception:", repr(exc))
        traceback.print_exc()
        raise

    print()
    print("Raw reconstruct() returned shape:", results.shape)
    abnormal = bool(np.isnan(results).any() or np.isinf(results).any())
    print("reconstruct() returned NaN/inf:", abnormal)
    if len(source_frame_map) and results.shape[0] == len(source_frame_map):
        print("raw result row index directly matches video frame index over the source range.")
    if results.shape[0] >= 29:
        first_29_placeholder = bool(np.all(results[:29] == -1))
        print("raw rows 0..28 all equal [-1,-1,-1]:", first_29_placeholder)
    if results.shape[0] > 29:
        print("raw row 29:", results[29])
    if results.shape[0] > 452:
        print("raw row 452:", results[452])

    aligned = attach_alignment(results, frame_map)
    output_3d = rally_dir / f"reconstructed_3d_{OUTPUT_SUFFIX}.csv"
    save_3d_csv(aligned, output_3d)

    shot_diag = shot_diagnostics(aligned, shot_segments)
    shot_diag_path = rally_dir / f"shot_diagnostics_{OUTPUT_SUFFIX}.csv"
    shot_diag.to_csv(shot_diag_path, index=False)
    print("Saved shot diagnostics:", shot_diag_path)

    reproj = compute_reprojection(data["court3d"], data["raw_trajectory"], aligned)
    output_reproj = rally_dir / f"reprojection_{OUTPUT_SUFFIX}.csv"
    save_reprojection_csv(reproj, output_reproj)
    reproj_summary = print_reprojection_summary(reproj)

    make_plots(rally_dir, aligned, reproj, get_real_hit_frames(data["hits"]), output_suffix=OUTPUT_SUFFIX)
    final_summary(shot_diag, reproj_summary, aligned)


if __name__ == "__main__":
    main()
