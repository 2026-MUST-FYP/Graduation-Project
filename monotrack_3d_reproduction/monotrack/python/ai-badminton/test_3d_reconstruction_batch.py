"""
Batch synthetic benchmark for MonoTrack 3D reconstruction.

This file does not modify MonoTrack source code.  It copies the minimum
reconstruction/loss logic needed for controlled A/B/D experiments:

A. Baseline
   Original public MonoTrack time sampling and no symmetric start prior.
B. Time alignment only
   Experimental loss variant that aligns frame 0 observation with the true
   t=0 3D position, without adding a start prior.
D. Time alignment + start prior
   Experimental loss variant with the same time alignment as B plus a start
   XY prior symmetric with MonoTrack's receiving-player drift loss.

The synthetic 3D trajectories use MonoTrack's own integration order:
    v += dt * (g - C * ||v|| * v)
    x += dt * v
"""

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
PORD = 6

RANDOM_SEED = 20240520
N_TRAJECTORIES = 100
MAX_GENERATION_ATTEMPTS = 20000
PLAYER_NOISE_METERS = 0.5

GRAVITY = np.array([0.0, 0.0, -9.8])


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


def make_pose_table(base_court_xy, n_frames):
    base_pixel = world_to_pixel([base_court_xy[0], base_court_xy[1], 0.0])
    rows = [make_pose_frame(base_pixel) for _ in range(n_frames)]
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


def make_hits(n_frames):
    return pd.DataFrame(
        {
            "frame": list(range(n_frames)),
            "hit": [1] + [0] * (n_frames - 2) + [2],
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

            drift_loss += np.linalg.norm(x[:2] - e2d, ord=PORD) ** PORD
            return reproj_loss ** (1.0 / PORD) + (norm_scale * drift_loss) ** (1.0 / PORD)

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

    return objective


def reconstruct_variant(court3d, poses, trajectory, hits, variant):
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
        fix_time_alignment=variant["fix_time_alignment"],
        add_start_prior=variant["add_start_prior"],
    )

    res = scipy.optimize.minimize(objective, initg, bounds=bounds, method="SLSQP")
    reconstructed = rollout(res.x, frame_span, FPS)[:-1]
    frames = list(range(st[0], en[0]))
    return res, reconstructed, frames


def is_valid_trajectory(gt_xyz, direction):
    start = gt_xyz[0]
    end = gt_xyz[-1]
    net_idx = int(np.argmin(np.abs(gt_xyz[:, 1] - COURT_L / 2.0)))
    net_z = gt_xyz[net_idx, 2]
    max_z = gt_xyz[:, 2].max()
    min_z = gt_xyz[:, 2].min()

    if not (0.4 <= start[2] <= 2.4 and 0.25 <= end[2] <= 2.6):
        return False
    if not (1.65 <= net_z <= 4.2):
        return False
    if not (1.0 <= max_z <= 4.5):
        return False
    if min_z <= 0.05:
        return False
    if not (0.35 <= end[0] <= COURT_W - 0.35 and 0.35 <= end[1] <= COURT_L - 0.35):
        return False

    if direction < 0:
        return start[1] > COURT_L / 2.0 + 1.2 and end[1] < COURT_L / 2.0 - 1.2
    return start[1] < COURT_L / 2.0 - 1.2 and end[1] > COURT_L / 2.0 + 1.2


def generate_one_trajectory(rng):
    direction = -1 if rng.random() < 0.5 else 1
    frame_span = int(rng.integers(21, 37))

    if direction < 0:
        y0 = rng.uniform(9.2, 11.5)
        vy = -rng.uniform(7.5, 12.5)
    else:
        y0 = rng.uniform(1.9, 4.2)
        vy = rng.uniform(7.5, 12.5)

    x0 = rng.uniform(1.1, COURT_W - 1.1)
    z0 = rng.uniform(1.1, 2.0)
    vx = rng.uniform(-1.2, 1.2)
    vz = rng.uniform(2.2, 5.8)
    drag = rng.uniform(0.02, 0.10)

    x_init = np.array([x0, y0, z0])
    v_init = np.array([vx, vy, vz])
    gt_xyz = integrate_monotrack_dynamics(x_init, v_init, drag, frame_span, FPS)

    if not is_valid_trajectory(gt_xyz, direction):
        return None

    return {
        "gt_xyz": gt_xyz,
        "x0": x_init,
        "v0": v_init,
        "drag": drag,
        "frame_span": frame_span,
        "direction": direction,
    }


def generate_dataset(rng, n_trajectories):
    samples = []
    attempts = 0
    while len(samples) < n_trajectories and attempts < MAX_GENERATION_ATTEMPTS:
        attempts += 1
        sample = generate_one_trajectory(rng)
        if sample is not None:
            sample["sample_id"] = len(samples)
            samples.append(sample)

    if len(samples) < n_trajectories:
        raise RuntimeError(
            f"Generated only {len(samples)} valid trajectories after {attempts} attempts"
        )

    print(f"Generated {len(samples)} valid trajectories from {attempts} attempts")
    return samples


def apply_player_noise(rng, xy, noise_meters):
    noisy = np.array(xy, dtype=float) + rng.uniform(-noise_meters, noise_meters, size=2)
    return np.array([
        np.clip(noisy[0], 0.05, COURT_W - 0.05),
        np.clip(noisy[1], 0.05, COURT_L - 0.05),
    ])


def run_sample(court3d, sample, benchmark_name, rng, player_noise_meters, variants):
    gt_xyz = sample["gt_xyz"]
    n_frames = gt_xyz.shape[0]
    trajectory = make_projected_trajectory(court3d, gt_xyz)
    hits = make_hits(n_frames)

    start_xy = gt_xyz[0, :2]
    end_xy = gt_xyz[-1, :2]
    if player_noise_meters > 0:
        start_xy = apply_player_noise(rng, start_xy, player_noise_meters)
        end_xy = apply_player_noise(rng, end_xy, player_noise_meters)

    poses = [make_pose_table(start_xy, n_frames), make_pose_table(end_xy, n_frames)]
    out = []
    for variant in variants:
        try:
            res, reconstructed, frames = reconstruct_variant(court3d, poses, trajectory, hits, variant)
            aligned_gt = gt_xyz[frames]
            errors_3d = np.linalg.norm(reconstructed - aligned_gt, axis=1)
            reconstructed_uv = np.array([court3d.project_uv(p) for p in reconstructed])
            gt_uv = np.array([[trajectory.X[f], trajectory.Y[f]] for f in frames])
            reproj_errors = np.linalg.norm(reconstructed_uv - gt_uv, axis=1)

            out.append(
                {
                    "benchmark": benchmark_name,
                    "sample_id": sample["sample_id"],
                    "variant": variant["name"],
                    "success": bool(res.success),
                    "mean_3d_m": float(errors_3d.mean()),
                    "median_3d_m": float(np.median(errors_3d)),
                    "std_3d_m": float(errors_3d.std()),
                    "p90_3d_m": float(np.percentile(errors_3d, 90)),
                    "max_3d_m": float(errors_3d.max()),
                    "mean_reproj_px": float(reproj_errors.mean()),
                }
            )
        except Exception as exc:
            out.append(
                {
                    "benchmark": benchmark_name,
                    "sample_id": sample["sample_id"],
                    "variant": variant["name"],
                    "success": False,
                    "mean_3d_m": np.nan,
                    "median_3d_m": np.nan,
                    "std_3d_m": np.nan,
                    "p90_3d_m": np.nan,
                    "max_3d_m": np.nan,
                    "mean_reproj_px": np.nan,
                    "error": repr(exc),
                }
            )
    return out


def summarize_results(results, benchmark_name, variant_names):
    rows = []
    for variant_name in variant_names:
        variant_rows = [r for r in results if r["benchmark"] == benchmark_name and r["variant"] == variant_name]
        successful = [r for r in variant_rows if r["success"] and np.isfinite(r["mean_3d_m"])]
        failed_count = len(variant_rows) - len(successful)

        if successful:
            mean_errors = np.array([r["mean_3d_m"] for r in successful])
            medians = np.array([r["median_3d_m"] for r in successful])
            stds = np.array([r["std_3d_m"] for r in successful])
            p90s = np.array([r["p90_3d_m"] for r in successful])
            maxes = np.array([r["max_3d_m"] for r in successful])
            reproj = np.array([r["mean_reproj_px"] for r in successful])
            rows.append(
                {
                    "variant": variant_name,
                    "success": len(successful),
                    "failed": failed_count,
                    "mean_cm": mean_errors.mean() * 100,
                    "median_cm": np.median(medians) * 100,
                    "std_cm": mean_errors.std() * 100,
                    "p90_cm": np.percentile(mean_errors, 90) * 100,
                    "max_cm": maxes.max() * 100,
                    "mean_reproj_px": reproj.mean(),
                    "overall_average_cm": mean_errors.mean() * 100,
                    "within_trajectory_std_mean_cm": stds.mean() * 100,
                    "within_trajectory_p90_mean_cm": p90s.mean() * 100,
                }
            )
        else:
            rows.append(
                {
                    "variant": variant_name,
                    "success": 0,
                    "failed": failed_count,
                    "mean_cm": np.nan,
                    "median_cm": np.nan,
                    "std_cm": np.nan,
                    "p90_cm": np.nan,
                    "max_cm": np.nan,
                    "mean_reproj_px": np.nan,
                    "overall_average_cm": np.nan,
                    "within_trajectory_std_mean_cm": np.nan,
                    "within_trajectory_p90_mean_cm": np.nan,
                }
            )
    return rows


def print_summary_table(title, rows):
    print()
    print(f"{title}:")
    print("Variant | Success | Failed | Mean | Median | Std | P90 | Max | Mean Reproj")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:")
    for row in rows:
        print(
            f"{row['variant']} | "
            f"{row['success']} | "
            f"{row['failed']} | "
            f"{row['mean_cm']:.3f} cm | "
            f"{row['median_cm']:.3f} cm | "
            f"{row['std_cm']:.3f} cm | "
            f"{row['p90_cm']:.3f} cm | "
            f"{row['max_cm']:.3f} cm | "
            f"{row['mean_reproj_px']:.3f} px"
        )


def print_per_trajectory_mean_table(results, benchmark_name, variant_names):
    sample_ids = sorted(
        {
            r["sample_id"]
            for r in results
            if r["benchmark"] == benchmark_name
        }
    )
    by_key = {
        (r["sample_id"], r["variant"]): r
        for r in results
        if r["benchmark"] == benchmark_name
    }

    print()
    print(f"{benchmark_name} per-trajectory mean 3D error:")
    print("Sample | " + " | ".join(variant_names))
    print("---: | " + " | ".join(["---:"] * len(variant_names)))
    for sample_id in sample_ids:
        cells = []
        for variant_name in variant_names:
            row = by_key[(sample_id, variant_name)]
            if row["success"] and np.isfinite(row["mean_3d_m"]):
                cells.append(f"{row['mean_3d_m'] * 100:.3f} cm")
            else:
                cells.append("FAILED")
        print(f"{sample_id} | " + " | ".join(cells))


def main():
    print("MonoTrack batch synthetic 3D reconstruction benchmark")
    print("N_TRAJECTORIES:", N_TRAJECTORIES)
    print("RANDOM_SEED:", RANDOM_SEED)
    print("FPS:", FPS)
    print("No 2D shuttle pixel noise is added.")

    rng = np.random.default_rng(RANDOM_SEED)
    court3d = make_court3d()
    samples = generate_dataset(rng, N_TRAJECTORIES)

    variants = [
        {"name": "A. Baseline", "fix_time_alignment": False, "add_start_prior": False},
        {"name": "B. Time alignment only", "fix_time_alignment": True, "add_start_prior": False},
        # Keep this disabled by default for runtime. Enable if the C ablation is needed again.
        # {"name": "C. Start prior only", "fix_time_alignment": False, "add_start_prior": True},
        {"name": "D. Time alignment + start prior", "fix_time_alignment": True, "add_start_prior": True},
    ]
    variant_names = [v["name"] for v in variants]

    benchmarks = [
        ("Ideal", 0.0),
        ("Player noise +/-0.5 m", PLAYER_NOISE_METERS),
    ]

    all_results = []
    for benchmark_name, noise_meters in benchmarks:
        print()
        print(f"Running benchmark: {benchmark_name}")
        benchmark_rng = np.random.default_rng(RANDOM_SEED + int(noise_meters * 1000) + 17)
        for i, sample in enumerate(samples, start=1):
            if i % 10 == 0 or i == 1 or i == len(samples):
                print(f"  sample {i}/{len(samples)}")
            all_results.extend(
                run_sample(court3d, sample, benchmark_name, benchmark_rng, noise_meters, variants)
            )

    for benchmark_name, _ in benchmarks:
        rows = summarize_results(all_results, benchmark_name, variant_names)
        print_summary_table(benchmark_name, rows)
        print_per_trajectory_mean_table(all_results, benchmark_name, variant_names)
        print("Overall average mean 3D error by variant:")
        for row in rows:
            print(f"  {row['variant']}: {row['overall_average_cm']:.3f} cm")

    failed = [r for r in all_results if not r["success"]]
    if failed:
        print()
        print("Failed optimization records:")
        for row in failed[:10]:
            print(row)
        if len(failed) > 10:
            print(f"... {len(failed) - 10} more failures")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Batch benchmark failed with exception:")
        traceback.print_exc()
        raise
