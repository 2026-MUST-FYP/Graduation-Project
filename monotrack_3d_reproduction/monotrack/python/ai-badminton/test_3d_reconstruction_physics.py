import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ai_badminton.rally_reconstructor import Court3D, RallyReconstructor


COURT_W = 6.1
COURT_L = 13.4
FPS = 30
SUBSTEPS = 30
N_SEGMENT_FRAMES = 27
N_FRAMES = N_SEGMENT_FRAMES + 1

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
    return Court3D(corners, pole_tips), corners, pole_tips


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


def get_reconstruct_frame_alignment(hits):
    hit_frame = [(i, x) for i, x in enumerate(hits.hit) if x > 0]
    if not hit_frame:
        return []

    if hit_frame[0][0] != 0:
        hit_frame = [(0, 3 - hit_frame[0][1])] + hit_frame

    frames = []
    for st, en in zip(hit_frame, hit_frame[1:]):
        # reconstruct_one_hit returns frames st[0]..en[0], but reconstruct()
        # appends traj[:-1] to avoid duplicating the next shot's start point.
        frames.extend(range(st[0], en[0]))
    return frames


def evaluate_reconstruction(court3d, trajectory, gt_xyz, reconstructed, hits):
    aligned_frames = get_reconstruct_frame_alignment(hits)
    if len(aligned_frames) != reconstructed.shape[0]:
        raise ValueError(
            "Alignment length mismatch: "
            f"{len(aligned_frames)} frames for {reconstructed.shape[0]} reconstructed rows"
        )

    aligned_gt = gt_xyz[aligned_frames]
    errors_3d = np.linalg.norm(reconstructed - aligned_gt, axis=1)

    reconstructed_uv = np.array([court3d.project_uv(p) for p in reconstructed])
    gt_uv = np.array([[trajectory.X[f], trajectory.Y[f]] for f in aligned_frames])
    reprojection_errors = np.linalg.norm(reconstructed_uv - gt_uv, axis=1)

    print("alignment frames:", aligned_frames)
    print("3D error summary:")
    print(f"  mean:   {errors_3d.mean():.6f} m ({errors_3d.mean() * 100:.3f} cm)")
    print(f"  median: {np.median(errors_3d):.6f} m ({np.median(errors_3d) * 100:.3f} cm)")
    print(f"  max:    {errors_3d.max():.6f} m ({errors_3d.max() * 100:.3f} cm)")
    print(f"2D reprojection mean error: {reprojection_errors.mean():.6f} px")

    print("per-frame error table:")
    print("frame | GT XYZ                         | reconstructed XYZ              | 3D error (m) | reproj error (px)")
    for row, frame in enumerate(aligned_frames):
        gt = aligned_gt[row]
        pred = reconstructed[row]
        print(
            f"{frame:5d} | "
            f"[{gt[0]:8.4f}, {gt[1]:8.4f}, {gt[2]:8.4f}] | "
            f"[{pred[0]:8.4f}, {pred[1]:8.4f}, {pred[2]:8.4f}] | "
            f"{errors_3d[row]:12.6f} | "
            f"{reprojection_errors[row]:16.6f}"
        )


def main():
    print("Creating physics-consistent synthetic inputs for MonoTrack 3D reconstruction")

    court3d, corners, pole_tips = make_court3d()
    gt_xyz = integrate_monotrack_dynamics(
        INITIAL_POSITION,
        INITIAL_VELOCITY,
        DRAG_COEFFICIENT,
        N_SEGMENT_FRAMES,
        FPS,
    )
    trajectory = make_projected_trajectory(court3d, gt_xyz)
    hits = make_hits()

    bottom_player = make_pose_table(gt_xyz[0, :2])
    top_player = make_pose_table(gt_xyz[-1, :2])
    poses = [bottom_player, top_player]

    duration = N_SEGMENT_FRAMES / float(FPS)
    net_idx = int(np.argmin(np.abs(gt_xyz[:, 1] - COURT_L / 2.0)))

    print("ground truth initial position:", INITIAL_POSITION)
    print("ground truth initial velocity:", INITIAL_VELOCITY)
    print("ground truth drag coefficient:", DRAG_COEFFICIENT)
    print("FPS:", FPS)
    print("trajectory duration:", f"{duration:.3f} s")
    print("trajectory frame count:", gt_xyz.shape[0])
    print("ground truth final position:", gt_xyz[-1])
    print("ground truth max height:", f"{gt_xyz[:, 2].max():.4f} m")
    print("ground truth net-crossing sample frame:", net_idx)
    print("ground truth net-crossing XYZ:", gt_xyz[net_idx])
    print("corners:", np.array(corners).shape)
    print("pole_tips:", np.array(pole_tips).shape)
    print("bottom pose table:", bottom_player.shape)
    print("top pose table:", top_player.shape)
    print("trajectory X length:", len(trajectory.X))
    print("trajectory Y length:", len(trajectory.Y))
    print("hits:", hits.shape)

    try:
        print("Instantiating RallyReconstructor")
        reconstructor = RallyReconstructor(
            court3d,
            poses,
            trajectory,
            hits,
            filter_trajectory=True,
        )

        print("Calling reconstruct()")
        reconstructed = reconstructor.reconstruct(fps=FPS, recon_first=True)

        print("reconstructed trajectory shape:", reconstructed.shape)
        print("first reconstructed XYZ rows:")
        print(reconstructed[: min(5, len(reconstructed))])
        evaluate_reconstruction(court3d, trajectory, gt_xyz, reconstructed, hits)
    except Exception:
        print("Physics-consistent 3D reconstruction test failed with exception:")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
