"""
Controlled real-rally time-alignment ablation for MonoTrack 3D reconstruction.

A = saved original public MonoTrack baseline, read from *_baseline_aligned files.
B = experimental time-aligned variant implemented in this script only.

This script does not modify MonoTrack source code or any annotation input file.
It does not add the synthetic start prior and does not change optimizer, bounds,
physics model, loss weights, player priors, court calibration, hits, fps, or
trajectory observations. The only algorithmic change in B is the reprojection
loss time index/order inside reconstruct_one_hit.
"""

import argparse
import math
import sys
import traceback
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.optimize

if not hasattr(np, "NaN"):
    np.NaN = np.nan

SRC_PATH = Path(__file__).resolve().parent / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2.0
SUBSTEPS = 30
GRAVITY = np.array([0.0, 0.0, -9.8])
PORD = 6
OUTPUT_SUFFIX = "time_aligned"
BASELINE_SUFFIX = "baseline_aligned"
DEFAULT_RALLY_DIR = Path(
    r"D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001"
)
OUTLIER_SHOTS = {3, 7, 12}


def import_monotrack():
    try:
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise
        sys.modules["ipywidgets"] = types.SimpleNamespace(Textarea=lambda *args, **kwargs: None)
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.pose import Pose, read_player_poses
    from ai_badminton.trajectory import Trajectory
    from ai_badminton.rally_reconstructor import Court3D
    return read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Trajectory, Court3D


read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Trajectory, Court3D = import_monotrack()


def read_fps(rally_dir):
    return float((rally_dir / "fps.txt").read_text(encoding="utf-8").strip())


def read_inputs(rally_dir):
    court_pts = read_court(str(rally_dir / "court.out"))
    corners, pole_tips = court_points_to_corners_and_poles(court_pts)
    court3d = Court3D(corners, pole_tips)
    poses = read_player_poses(str(rally_dir / "rally"))
    trajectory = Trajectory(str(rally_dir / "trajectory.csv"), interp=True)
    raw_trajectory = pd.read_csv(rally_dir / "trajectory.csv")
    hits = pd.read_csv(rally_dir / "hits.csv")
    fps = read_fps(rally_dir)
    return court3d, poses, trajectory, raw_trajectory, hits, fps


def get_real_hit_frames(hits):
    return [(i, int(x)) for i, x in enumerate(hits.hit.tolist()) if int(x) > 0]


def get_location(court3d, poses, player_id, frame_id):
    xy = poses[player_id - 1].iloc[frame_id].tolist()
    pose = Pose()
    pose.init_from_kparray(xy)
    mid_pt = pose.get_base()
    court_pt = court3d.pixel_to_court(mid_pt)
    return np.array([court_pt[0] * COURT_W, court_pt[1] * COURT_L], dtype=float)


def project_uv_from_cam(cam_proj, x):
    q = cam_proj[:, :3] @ x + cam_proj[:, 3]
    return q[:2] / q[2]


def get_initial_guess_and_bounds(s2d, e2d, frame_span, fps, s3d=None):
    height_guess = 1.7
    xg = np.array(s2d.tolist() + [height_guess], dtype=float)
    if s3d is not None:
        xg = np.array(s3d, dtype=float)

    td = frame_span / float(fps)
    vg = np.array(((e2d - s2d) / td).tolist() + [9.8 * td / 2.0 - 1.0 / td], dtype=float)
    cg = 0.2
    initg = np.concatenate([xg, vg, np.array([cg], dtype=float)])

    # Same final bounds as original RallyReconstructor.reconstruct_one_hit().
    bounds = (
        [(0, COURT_W), (0, COURT_L / 2.0), (0.1, 6)]
        + [(-150, 150)]
        + [(0, 150)]
        + [(-150, 150)]
        + [(0, 0.4)]
    )
    if s2d[1] > COURT_L / 2.0:
        bounds[1] = (COURT_L / 2.0, COURT_L)
        bounds[4] = (-150, 0)
    return initg, bounds


def rollout_original_order(p, frame_span, fps, fr_adjust):
    x = np.array(p[:3], dtype=float)
    v = np.array(p[3:-1], dtype=float)
    c = float(p[-1])
    dt = fr_adjust / (fps * SUBSTEPS)
    res = []
    for t in range(SUBSTEPS * frame_span + 1):
        v += dt * (GRAVITY - c * np.linalg.norm(v) * v)
        if t % SUBSTEPS == 0:
            res.append(np.array(x))
        x += dt * v
    return np.array(res)


def reconstruct_one_hit_time_aligned(court3d, trajectory, s2d, e2d, frame_range, s3d=None, fps=25, fr_adjust=30.0 / 25.0):
    """Experimental B variant: original MonoTrack except reprojection time alignment.

    Original loss projects x inside the substep loop at t % substeps == 0 before
    the x += dt*v update for that final substep, then compares it to trajectory[tid].
    Here frame k's observation is compared to the state saved for frame k by the
    original rollout order, then the state is advanced to the next frame.
    """
    frame_span = int(frame_range[1] - frame_range[0])
    initg, bounds = get_initial_guess_and_bounds(s2d, e2d, frame_span, fps, s3d=s3d)
    cam_proj = court3d.camProj
    norm_scale = np.linalg.norm(cam_proj[:3, :3], ord=2)
    dt = fr_adjust / (fps * SUBSTEPS)

    def objective(p):
        x = np.array(p[:3], dtype=float)
        if s3d is not None:
            x = np.array(s3d, dtype=float)
        v = np.array(p[3:-1], dtype=float)
        c = float(p[-1])

        reproj_loss = 0.0
        drift_loss = 0.0

        for frame_offset in range(frame_span):
            obs_idx = frame_range[0] + frame_offset
            if trajectory.X[obs_idx] != 0 and trajectory.X[obs_idx] == trajectory.X[obs_idx]:
                z = project_uv_from_cam(cam_proj, x)
                z_obs = np.array([trajectory.X[obs_idx], trajectory.Y[obs_idx]], dtype=float)
                reproj_loss += np.linalg.norm(z - z_obs, ord=PORD) ** PORD

            for _ in range(SUBSTEPS):
                v += dt * (GRAVITY - c * np.linalg.norm(v) * v)
                x += dt * v

        # Same receiving-player drift prior scale as the original objective.
        drift_loss += np.linalg.norm(x[:2] - e2d) ** PORD
        pinv = 1.0 / PORD
        return reproj_loss ** pinv + (norm_scale * drift_loss) ** pinv

    res = scipy.optimize.minimize(objective, initg, bounds=bounds, method="SLSQP")
    full_traj = rollout_original_order(res.x, frame_span, fps, fr_adjust)
    return full_traj, res, initg, bounds


def reconstruct_time_aligned_real_shots(court3d, poses, trajectory, hits, fps):
    real_hits = get_real_hit_frames(hits)
    fr_adjust = 30.0 / fps
    rows = []
    optimizer_rows = []
    s3d = None

    for shot_index, (st, en) in enumerate(zip(real_hits, real_hits[1:])):
        start_frame, hitting_player = st
        end_frame, receiving_player = en
        s2d = get_location(court3d, poses, hitting_player, start_frame)
        e2d = get_location(court3d, poses, receiving_player, end_frame)
        full_traj, res, initg, _bounds = reconstruct_one_hit_time_aligned(
            court3d,
            trajectory,
            s2d,
            e2d,
            [start_frame, end_frame],
            s3d=s3d,
            fps=fps,
            fr_adjust=fr_adjust,
        )

        last_pt = court3d.project_uv(full_traj[-1])
        last_pix = np.array([trajectory.X[end_frame], trajectory.Y[end_frame]], dtype=float)
        if np.linalg.norm(last_pt - last_pix) < 40:
            s3d = full_traj[-1]
        else:
            s3d = None

        kept = full_traj[:-1]
        for offset, xyz in enumerate(kept):
            rows.append(
                {
                    "frame": start_frame + offset,
                    "shot_index": shot_index,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "hitting_player": int(hitting_player),
                    "receiving_player": int(receiving_player),
                    "X": float(xyz[0]),
                    "Y": float(xyz[1]),
                    "Z": float(xyz[2]),
                }
            )
        optimizer_rows.append(
            {
                "shot_index": shot_index,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "success": bool(res.success),
                "status": int(res.status),
                "message": str(res.message),
                "objective": float(res.fun),
                "nit": int(res.nit),
                "x0": float(res.x[0]),
                "y0": float(res.x[1]),
                "z0": float(res.x[2]),
                "vx0": float(res.x[3]),
                "vy0": float(res.x[4]),
                "vz0": float(res.x[5]),
                "drag": float(res.x[6]),
                "init_x0": float(initg[0]),
                "init_y0": float(initg[1]),
                "init_z0": float(initg[2]),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(optimizer_rows)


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


def shot_diagnostics(aligned):
    rows = []
    for shot_index, sdf in aligned.groupby("shot_index"):
        xyz = sdf[["X", "Y", "Z"]].to_numpy(dtype=float)
        row = {
            "shot_index": int(shot_index),
            "start_frame": int(sdf["start_frame"].iloc[0]),
            "end_frame": int(sdf["end_frame"].iloc[0]),
            "hitting_player": int(sdf["hitting_player"].iloc[0]),
            "receiving_player": int(sdf["receiving_player"].iloc[0]),
            "frame_count": int(len(sdf)),
            "reconstructed_frame_count": int(len(sdf)),
            "start_X": float(xyz[0, 0]),
            "start_Y": float(xyz[0, 1]),
            "start_Z": float(xyz[0, 2]),
            "end_X": float(xyz[-1, 0]),
            "end_Y": float(xyz[-1, 1]),
            "end_Z": float(xyz[-1, 2]),
            "max_Z": float(np.nanmax(xyz[:, 2])),
            "min_Z": float(np.nanmin(xyz[:, 2])),
            "min_X": float(np.nanmin(xyz[:, 0])),
            "max_X": float(np.nanmax(xyz[:, 0])),
            "min_Y": float(np.nanmin(xyz[:, 1])),
            "max_Y": float(np.nanmax(xyz[:, 1])),
            "crosses_net_y_6_7": bool(point_crosses_net(xyz[:, 1])),
            "has_nan": bool(np.isnan(xyz).any()),
            "has_inf": bool(np.isinf(xyz).any()),
            "court_boundary_violation": bool(court_boundary_violation(xyz)),
            "negative_Z": bool(np.nanmin(xyz[:, 2]) < 0),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def reprojection_summary(reproj):
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    return {
        "mean": float(valid["reprojection_error_px"].mean()),
        "median": float(valid["reprojection_error_px"].median()),
        "max": float(valid["reprojection_error_px"].max()),
        "valid_count": int(len(valid)),
    }


def per_shot_reprojection(reproj):
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    rows = []
    for shot_index, sdf in valid.groupby("shot_index"):
        rows.append(
            {
                "shot_index": int(shot_index),
                "mean_px": float(sdf["reprojection_error_px"].mean()),
                "median_px": float(sdf["reprojection_error_px"].median()),
                "max_px": float(sdf["reprojection_error_px"].max()),
                "valid_observation_count": int(len(sdf)),
            }
        )
    return pd.DataFrame(rows)


def make_plots(rally_dir, aligned, reproj, hit_frames):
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
    ax.set_title("MonoTrack real rally time-aligned ablation")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(rally_dir / "reconstructed_3d_time_aligned.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    ax.plot(valid["frame"], valid["reprojection_error_px"], marker=".", linewidth=1)
    for frame, _player in hit_frames:
        ax.axvline(frame, color="r", alpha=0.25, linewidth=1)
    ax.set_xlabel("frame")
    ax.set_ylabel("reprojection error (px)")
    ax.set_title("Time-aligned 2D reprojection error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(rally_dir / "reprojection_error_time_aligned.png", dpi=180)
    plt.close(fig)


def load_baseline_outputs(rally_dir):
    recon_path = rally_dir / f"reconstructed_3d_{BASELINE_SUFFIX}.csv"
    reproj_path = rally_dir / f"reprojection_{BASELINE_SUFFIX}.csv"
    diag_path = rally_dir / f"shot_diagnostics_{BASELINE_SUFFIX}.csv"
    missing = [p for p in [recon_path, reproj_path, diag_path] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing baseline aligned outputs: " + ", ".join(map(str, missing)))
    recon = pd.read_csv(recon_path)
    reproj = pd.read_csv(reproj_path)
    diag = pd.read_csv(diag_path)
    if "shot_index" not in reproj.columns:
        frame_to_shot = recon[["frame", "shot_index"]].drop_duplicates("frame")
        reproj = reproj.merge(frame_to_shot, on="frame", how="left")
    return recon, reproj, diag


def build_comparison(baseline_reproj, baseline_diag, ta_reproj, ta_diag):
    base_ps = per_shot_reprojection(baseline_reproj).rename(columns={
        "mean_px": "baseline_mean_px",
        "median_px": "baseline_median_px",
        "max_px": "baseline_max_px",
    })
    ta_ps = per_shot_reprojection(ta_reproj).rename(columns={
        "mean_px": "time_aligned_mean_px",
        "median_px": "time_aligned_median_px",
        "max_px": "time_aligned_max_px",
    })
    base_diag = baseline_diag[["shot_index", "start_frame", "end_frame", "court_boundary_violation"]].rename(
        columns={"court_boundary_violation": "baseline_boundary_violation"}
    )
    ta_diag_small = ta_diag[["shot_index", "court_boundary_violation"]].rename(
        columns={"court_boundary_violation": "time_aligned_boundary_violation"}
    )
    comp = base_diag.merge(base_ps, on="shot_index", how="left")
    comp = comp.merge(ta_ps, on="shot_index", how="left")
    comp = comp.merge(ta_diag_small, on="shot_index", how="left")
    comp["delta_mean_px"] = comp["baseline_mean_px"] - comp["time_aligned_mean_px"]
    cols = [
        "shot_index", "start_frame", "end_frame",
        "baseline_mean_px", "time_aligned_mean_px", "delta_mean_px",
        "baseline_median_px", "time_aligned_median_px",
        "baseline_max_px", "time_aligned_max_px",
        "baseline_boundary_violation", "time_aligned_boundary_violation",
    ]
    return comp[cols]


def print_plausibility(label, diag):
    print(f"{label} plausibility:")
    print("  court boundary violation shots:", int(diag["court_boundary_violation"].sum()))
    print("  negative Z shots:", int((diag["min_Z"] < 0).sum()))
    print("  max Z:", float(diag["max_Z"].max()))
    print("  crosses net count:", int(diag["crosses_net_y_6_7"].sum()))


def print_comparison_summary(baseline_reproj, baseline_diag, ta_reproj, ta_diag, comp):
    base = reprojection_summary(baseline_reproj)
    ta = reprojection_summary(ta_reproj)
    print()
    print("Baseline:")
    print("  mean:", f"{base['mean']:.4f} px")
    print("  median:", f"{base['median']:.4f} px")
    print("  max:", f"{base['max']:.4f} px")
    print("Time-aligned:")
    print("  mean:", f"{ta['mean']:.4f} px")
    print("  median:", f"{ta['median']:.4f} px")
    print("  max:", f"{ta['max']:.4f} px")

    improved = comp[comp["delta_mean_px"] > 0]
    worsened = comp[comp["delta_mean_px"] < 0]
    print()
    print("Shot-level mean reprojection comparison:")
    print("  improved shots:", len(improved), "/", len(comp))
    print("  worsened shots:", len(worsened), "/", len(comp))
    print("  mean improvement:", f"{comp['delta_mean_px'].mean():.4f} px")
    print("  median improvement:", f"{comp['delta_mean_px'].median():.4f} px")

    print()
    print("Largest 5 improvements:")
    print(comp.sort_values("delta_mean_px", ascending=False).head(5).to_string(index=False))
    print()
    print("Largest 5 worsenings:")
    print(comp.sort_values("delta_mean_px", ascending=True).head(5).to_string(index=False))

    print()
    print("Current baseline outlier shots:")
    for shot_index in sorted(OUTLIER_SHOTS):
        row = comp[comp["shot_index"] == shot_index]
        if row.empty:
            print(f"  shot {shot_index}: missing")
        else:
            print(row.to_string(index=False))

    print()
    print_plausibility("Baseline", baseline_diag)
    print_plausibility("Time-aligned", ta_diag)


def save_outputs(rally_dir, aligned, reproj, diag, optimizer_diag, comparison):
    aligned[["frame", "shot_index", "hitting_player", "X", "Y", "Z"]].to_csv(
        rally_dir / "reconstructed_3d_time_aligned.csv", index=False
    )
    reproj[["frame", "shot_index", "observed_X", "observed_Y", "reprojected_X", "reprojected_Y", "reprojection_error_px"]].to_csv(
        rally_dir / "reprojection_time_aligned.csv", index=False
    )
    diag.to_csv(rally_dir / "shot_diagnostics_time_aligned.csv", index=False)
    optimizer_diag.to_csv(rally_dir / "optimizer_diagnostics_time_aligned.csv", index=False)
    comparison.to_csv(rally_dir / "real_time_alignment_comparison.csv", index=False)
    print("Saved time-aligned outputs and comparison CSVs.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    args = parser.parse_args()
    rally_dir = args.rally_dir
    if not rally_dir.is_dir():
        raise FileNotFoundError(rally_dir)

    print("Real rally time-alignment ablation")
    print("A: read existing original baseline *_baseline_aligned files")
    print("B: experimental time alignment only; no start prior; no source-code edits")

    court3d, poses, trajectory, raw_trajectory, hits, fps = read_inputs(rally_dir)
    real_hits = get_real_hit_frames(hits)
    print("fps:", fps)
    print("real hit frames:", real_hits)
    print("real shot count:", max(0, len(real_hits) - 1))
    print("B handles only real shots; no virtual 0->first-hit segment.")

    baseline_recon, baseline_reproj, baseline_diag = load_baseline_outputs(rally_dir)
    print("Loaded baseline reconstructed rows:", len(baseline_recon))

    ta_aligned, optimizer_diag = reconstruct_time_aligned_real_shots(court3d, poses, trajectory, hits, fps)
    print("Time-aligned reconstructed rows:", len(ta_aligned))
    if len(ta_aligned):
        print("Time-aligned frame range:", int(ta_aligned["frame"].min()), "to", int(ta_aligned["frame"].max()))

    ta_reproj = compute_reprojection(court3d, raw_trajectory, ta_aligned)
    ta_diag = shot_diagnostics(ta_aligned)
    comparison = build_comparison(baseline_reproj, baseline_diag, ta_reproj, ta_diag)

    save_outputs(rally_dir, ta_aligned, ta_reproj, ta_diag, optimizer_diag, comparison)
    make_plots(rally_dir, ta_aligned, ta_reproj, real_hits)
    print_comparison_summary(baseline_reproj, baseline_diag, ta_reproj, ta_diag, comparison)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Real rally time-alignment ablation failed:")
        traceback.print_exc()
        raise
