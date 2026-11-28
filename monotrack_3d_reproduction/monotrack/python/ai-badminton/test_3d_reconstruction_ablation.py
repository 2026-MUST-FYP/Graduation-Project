import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.optimize

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ai_badminton.pose import Pose
from ai_badminton.rally_reconstructor import Court3D


COURT_W = 6.1
COURT_L = 13.4
FPS = 30
SUBSTEPS = 30
N_SEGMENT_FRAMES = 27
N_FRAMES = N_SEGMENT_FRAMES + 1
PORD = 6

GRAVITY = np.array([0.0, 0.0, -9.8])
INITIAL_POSITION = np.array([3.0, 10.6, 1.65])
INITIAL_VELOCITY = np.array([0.25, -10.5, 3.5])
DRAG_COEFFICIENT = 0.04


def world_to_pixel(point):
    x, y, z = point
    return [
        100.0 + (x / COURT_W) * 610.0,
        100.0 + (y / COURT_L) * 670.0 - z * 80.0,
    ]


def make_pose_frame(base_pixel):
    keypoints = np.zeros((17, 2), dtype=float)
    bx, by = base_pixel

    keypoints[0] = [bx, by - 150]
    keypoints[5] = [bx - 25, by - 105]
    keypoints[6] = [bx + 25, by - 105]
    keypoints[11] = [bx - 18, by - 55]
    keypoints[12] = [bx + 18, by - 55]
    keypoints[13] = [bx - 14, by - 25]
    keypoints[14] = [bx + 14, by - 25]
    keypoints[15] = [bx - 12, by]
    keypoints[16] = [bx + 12, by]

    return keypoints.reshape(-1)


def make_pose_table(base_court_xy):
    base_pixel = world_to_pixel([base_court_xy[0], base_court_xy[1], 0.0])
    rows = [make_pose_frame(base_pixel) for _ in range(N_FRAMES)]
    return pd.DataFrame(rows)


def integrate_monotrack_dynamics(x0, v0, drag_coefficient, n_segment_frames, fps):
    x = np.array(x0, dtype=float)
    v = np.array(v0, dtype=float)
    c = float(drag_coefficient)
    dt = 1.0 / (fps * SUBSTEPS)

    trajectory = []
    for t in range(SUBSTEPS * n_segment_frames + 1):
        v += dt * (GRAVITY - c * np.linalg.norm(v) * v)
        if t % SUBSTEPS == 0:
            trajectory.append(np.array(x))
        x += dt * v

    return np.array(trajectory)


def make_court3d():
    corners = [
        world_to_pixel([0.0, 0.0, 0.0]),
        world_to_pixel([COURT_W, 0.0, 0.0]),
        world_to_pixel([0.0, COURT_L, 0.0]),
        world_to_pixel([COURT_W, COURT_L, 0.0]),
    ]
    pole_tips = [
        world_to_pixel([0.0, COURT_L / 2.0, 1.55]),
        world_to_pixel([COURT_W, COURT_L / 2.0, 1.55]),
    ]
    return Court3D(corners, pole_tips)


def make_projected_trajectory(court3d, gt_xyz):
    uv = np.array([court3d.project_uv(p) for p in gt_xyz])
    return SimpleNamespace(X=uv[:, 0].tolist(), Y=uv[:, 1].tolist())


def make_hits():
    return pd.DataFrame(
        {
            "frame": list(range(N_FRAMES)),
            "hit": [1] + [0] * (N_FRAMES - 2) + [2],
        }
    )


def get_location(court3d, poses, player_id, frame_id):
    xy = poses[player_id - 1].iloc[frame_id].tolist()
    pose = Pose()
    pose.init_from_kparray(xy)
    mid_pt = pose.get_base()
    court_pt = court3d.pixel_to_court(mid_pt)
    return np.array([court_pt[0] * COURT_W, court_pt[1] * COURT_L])


def make_initial_guess_and_bounds(s2d, e2d, frame_span, fps):
    height_guess = 1.7
    xg = np.array(s2d.tolist() + [height_guess])
    td = frame_span / float(fps)
    vg = np.array(((e2d - s2d) / td).tolist() + [9.8 * td / 2 - 1.0 / td])
    cg = 0.2
    initg = np.concatenate([xg, vg, np.array([cg])])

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


def rollout(p, frame_span, fps):
    x = np.array(p[:3], dtype=float)
    v = np.array(p[3:-1], dtype=float)
    c = float(p[-1])
    dt = 1.0 / (fps * SUBSTEPS)

    trajectory = []
    for t in range(SUBSTEPS * frame_span + 1):
        v += dt * (GRAVITY - c * np.linalg.norm(v) * v)
        if t % SUBSTEPS == 0:
            trajectory.append(np.array(x))
        x += dt * v

    return np.array(trajectory)


def project_uv(cam_proj, x):
    q = cam_proj[:, :3] @ x + cam_proj[:, 3]
    return q[:2] / q[2]


def make_objective(court3d, trajectory, s2d, e2d, frame_range, fps, fix_time_alignment, add_start_prior):
    cam_proj = court3d.camProj
    norm_scale = np.linalg.norm(cam_proj[:3, :3], ord=2)
    frame_span = frame_range[1] - frame_range[0]
    dt = 1.0 / (fps * SUBSTEPS)

    def objective(p):
        x = np.array(p[:3], dtype=float)
        v = np.array(p[3:-1], dtype=float)
        c = float(p[-1])

        reproj_loss = 0.0
        drift_loss = 0.0
        tid = frame_range[0]

        if add_start_prior:
            drift_loss += np.linalg.norm(x[:2] - s2d, ord=PORD) ** PORD

        if fix_time_alignment:
            for frame_offset in range(frame_span):
                z = project_uv(cam_proj, x)
                obs_idx = frame_range[0] + frame_offset
                if trajectory.X[obs_idx] != 0 and trajectory.X[obs_idx] == trajectory.X[obs_idx]:
                    z_obs = np.array([trajectory.X[obs_idx], trajectory.Y[obs_idx]])
                    reproj_loss += np.linalg.norm(z - z_obs, ord=PORD) ** PORD

                for _ in range(SUBSTEPS):
                    v += dt * (GRAVITY - c * np.linalg.norm(v) * v)
                    x += dt * v
        else:
            for t in range(1, SUBSTEPS * frame_span + 1):
                v += dt * (GRAVITY - c * np.linalg.norm(v) * v)

                if t % SUBSTEPS == 0:
                    z = project_uv(cam_proj, x)
                    if trajectory.X[tid] != 0 and trajectory.X[tid] == trajectory.X[tid]:
                        z_obs = np.array([trajectory.X[tid], trajectory.Y[tid]])
                        reproj_loss += np.linalg.norm(z - z_obs, ord=PORD) ** PORD

                    tid += 1
                    if tid == frame_range[1]:
                        drift_loss += np.linalg.norm(x[:2] - e2d, ord=PORD) ** PORD

                x += dt * v

            return reproj_loss ** (1.0 / PORD) + (norm_scale * drift_loss) ** (1.0 / PORD)

        drift_loss += np.linalg.norm(x[:2] - e2d, ord=PORD) ** PORD
        return reproj_loss ** (1.0 / PORD) + (norm_scale * drift_loss) ** (1.0 / PORD)

    return objective


def reconstruct_variant(court3d, poses, trajectory, hits, variant_name, fix_time_alignment, add_start_prior):
    hit_frame = [(i, x) for i, x in enumerate(hits.hit) if x > 0]
    if hit_frame[0][0] != 0:
        hit_frame = [(0, 3 - hit_frame[0][1])] + hit_frame

    st, en = hit_frame[0], hit_frame[1]
    s2d = get_location(court3d, poses, st[1], st[0])
    e2d = get_location(court3d, poses, en[1], en[0])
    frame_span = en[0] - st[0]
    initg, bounds = make_initial_guess_and_bounds(s2d, e2d, frame_span, FPS)

    objective = make_objective(
        court3d,
        trajectory,
        s2d,
        e2d,
        [st[0], en[0]],
        FPS,
        fix_time_alignment=fix_time_alignment,
        add_start_prior=add_start_prior,
    )

    res = scipy.optimize.minimize(objective, initg, bounds=bounds, method="SLSQP")
    full_traj = rollout(res.x, frame_span, FPS)
    reconstructed = full_traj[:-1]

    return {
        "name": variant_name,
        "result": res,
        "reconstructed": reconstructed,
        "aligned_frames": list(range(st[0], en[0])),
        "s2d": s2d,
        "e2d": e2d,
        "initg": initg,
    }


def summarize_variant(court3d, trajectory, gt_xyz, variant):
    frames = variant["aligned_frames"]
    reconstructed = variant["reconstructed"]
    aligned_gt = gt_xyz[frames]

    errors_3d = np.linalg.norm(reconstructed - aligned_gt, axis=1)
    reconstructed_uv = np.array([court3d.project_uv(p) for p in reconstructed])
    gt_uv = np.array([[trajectory.X[f], trajectory.Y[f]] for f in frames])
    reproj_errors = np.linalg.norm(reconstructed_uv - gt_uv, axis=1)

    return {
        "name": variant["name"],
        "mean_cm": errors_3d.mean() * 100,
        "median_cm": np.median(errors_3d) * 100,
        "max_cm": errors_3d.max() * 100,
        "mean_reproj_px": reproj_errors.mean(),
        "frame0_cm": errors_3d[0] * 100,
        "last_cm": errors_3d[-1] * 100,
        "success": bool(variant["result"].success),
        "x0": variant["result"].x[:3],
        "v0": variant["result"].x[3:6],
        "drag": variant["result"].x[6],
        "fun": variant["result"].fun,
        "nit": variant["result"].nit,
    }


def print_variant_details(summary):
    print()
    print(summary["name"])
    print("  optimizer success:", summary["success"])
    print("  optimizer objective:", f"{summary['fun']:.6f}")
    print("  optimizer iterations:", summary["nit"])
    print("  optimized initial position:", summary["x0"])
    print("  optimized initial velocity:", summary["v0"])
    print("  optimized drag coefficient:", f"{summary['drag']:.8f}")
    print("  mean 3D error:", f"{summary['mean_cm']:.3f} cm")
    print("  median 3D error:", f"{summary['median_cm']:.3f} cm")
    print("  max 3D error:", f"{summary['max_cm']:.3f} cm")
    print("  mean 2D reprojection error:", f"{summary['mean_reproj_px']:.3f} px")
    print("  frame 0 3D error:", f"{summary['frame0_cm']:.3f} cm")
    print("  last frame 3D error:", f"{summary['last_cm']:.3f} cm")


def print_comparison_table(summaries):
    print()
    print("Variant | Mean 3D Error | Median | Max | Mean Reproj | Frame0 Error | Last Error")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---:")
    for s in summaries:
        print(
            f"{s['name']} | "
            f"{s['mean_cm']:.3f} cm | "
            f"{s['median_cm']:.3f} cm | "
            f"{s['max_cm']:.3f} cm | "
            f"{s['mean_reproj_px']:.3f} px | "
            f"{s['frame0_cm']:.3f} cm | "
            f"{s['last_cm']:.3f} cm"
        )


def main():
    print("MonoTrack 3D reconstruction ablation test")
    print("Baseline reproduces original MonoTrack loss timing and receiving-player drift_loss.")
    print("Experimental variants toggle time-aligned reprojection and symmetric start-position prior.")

    court3d = make_court3d()
    gt_xyz = integrate_monotrack_dynamics(
        INITIAL_POSITION,
        INITIAL_VELOCITY,
        DRAG_COEFFICIENT,
        N_SEGMENT_FRAMES,
        FPS,
    )
    trajectory = make_projected_trajectory(court3d, gt_xyz)
    hits = make_hits()
    poses = [make_pose_table(gt_xyz[0, :2]), make_pose_table(gt_xyz[-1, :2])]

    print("GT initial position:", INITIAL_POSITION)
    print("GT initial velocity:", INITIAL_VELOCITY)
    print("GT drag coefficient:", DRAG_COEFFICIENT)
    print("FPS:", FPS)
    print("Frame count:", gt_xyz.shape[0])
    print("Duration:", f"{N_SEGMENT_FRAMES / float(FPS):.3f} s")

    variants = [
        ("A. Baseline", False, False),
        ("B. Time alignment only", True, False),
        ("C. Start prior only", False, True),
        ("D. Time alignment + start prior", True, True),
    ]

    summaries = []
    for name, fix_time_alignment, add_start_prior in variants:
        variant = reconstruct_variant(
            court3d,
            poses,
            trajectory,
            hits,
            name,
            fix_time_alignment,
            add_start_prior,
        )
        summary = summarize_variant(court3d, trajectory, gt_xyz, variant)
        summaries.append(summary)
        print_variant_details(summary)

    print_comparison_table(summaries)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Ablation test failed with exception:")
        traceback.print_exc()
        raise
