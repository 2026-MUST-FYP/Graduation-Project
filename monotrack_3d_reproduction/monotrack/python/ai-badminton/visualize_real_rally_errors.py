"""Create reprojection and hit-boundary diagnostics from saved MonoTrack results.

This tool only reads the existing video, annotations, court calibration and
baseline 3D CSV. It does not run RallyReconstructor or edit any input data.
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COURT_W = 6.1
COURT_L = 13.4
NET_Y = 6.7
NET_H = 1.55
HIT_WINDOW = 5
DEFAULT_RALLY_DIR = Path(
    r"D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001"
)


def import_monotrack_geometry():
    src = Path(__file__).resolve().parent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.rally_reconstructor import Court3D
    return read_court, court_points_to_corners_and_poles, Court3D


def load_inputs(rally_dir):
    paths = {
        "video": rally_dir / "video.mp4",
        "trajectory": rally_dir / "trajectory.csv",
        "hits": rally_dir / "hits.csv",
        "court": rally_dir / "court.out",
        "reconstruction": rally_dir / "reconstructed_3d_baseline_aligned.csv",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required input files are missing:\n" + "\n".join(missing))

    trajectory = pd.read_csv(paths["trajectory"])
    hits = pd.read_csv(paths["hits"])
    recon = pd.read_csv(paths["reconstruction"])
    required_traj = {"Frame", "Visibility", "X", "Y"}
    required_recon = {"frame", "X", "Y", "Z"}
    if not required_traj.issubset(trajectory.columns):
        raise ValueError(f"trajectory.csv needs columns {sorted(required_traj)}")
    if not {"frame", "hit"}.issubset(hits.columns):
        raise ValueError("hits.csv needs frame and hit columns")
    if not required_recon.issubset(recon.columns):
        raise ValueError(f"reconstruction CSV needs columns {sorted(required_recon)}")

    # The repository's saved CSVs are 0-based and row-aligned to video frames.
    trajectory = trajectory.copy()
    hits = hits.copy()
    trajectory["Frame"] = pd.to_numeric(trajectory["Frame"], errors="coerce")
    hits["frame"] = pd.to_numeric(hits["frame"], errors="coerce")
    recon["frame"] = pd.to_numeric(recon["frame"], errors="coerce")
    if trajectory["Frame"].isna().any() or hits["frame"].isna().any() or recon["frame"].isna().any():
        raise ValueError("Found a non-numeric frame index")
    trajectory = trajectory.set_index(trajectory["Frame"].astype(int), drop=False)
    hits = hits.set_index(hits["frame"].astype(int), drop=False)

    read_court, court_points_to_corners_and_poles, Court3D = import_monotrack_geometry()
    pts = read_court(str(paths["court"]))
    corners, pole_tips = court_points_to_corners_and_poles(pts)
    court3d = Court3D(corners, pole_tips)
    return paths, trajectory, hits, recon, court3d


def valid_observation(trajectory, frame):
    if frame not in trajectory.index:
        return None
    row = trajectory.loc[frame]
    x = pd.to_numeric(row["X"], errors="coerce")
    y = pd.to_numeric(row["Y"], errors="coerce")
    visibility = pd.to_numeric(row["Visibility"], errors="coerce")
    if pd.isna(x) or pd.isna(y) or pd.isna(visibility):
        return None
    if int(visibility) != 1 or float(x) == 0 or float(y) == 0:
        return None
    return np.array([float(x), float(y)], dtype=float)


def project_saved_trajectory(court3d, trajectory, recon):
    projected = []
    for _, row in recon.iterrows():
        frame = int(row["frame"])
        xyz = np.array([row["X"], row["Y"], row["Z"]], dtype=float)
        uv = np.array([np.nan, np.nan], dtype=float)
        if np.isfinite(xyz).all():
            try:
                uv = np.asarray(court3d.project_uv(xyz), dtype=float)
            except Exception:
                pass
        if not np.isfinite(uv).all():
            uv[:] = np.nan
        obs = valid_observation(trajectory, frame)
        error = float(np.linalg.norm(uv - obs)) if obs is not None and np.isfinite(uv).all() else np.nan
        projected.append({
            "frame": frame,
            "shot_index": int(row["shot_index"]) if "shot_index" in row and pd.notna(row["shot_index"]) else -1,
            "X": float(xyz[0]), "Y": float(xyz[1]), "Z": float(xyz[2]),
            "observed_X": float(obs[0]) if obs is not None else np.nan,
            "observed_Y": float(obs[1]) if obs is not None else np.nan,
            "reprojected_X": float(uv[0]), "reprojected_Y": float(uv[1]),
            "reprojection_error_px": error,
        })
    return pd.DataFrame(projected)


def draw_overlay(frame, frame_idx, hits, reproj_by_frame):
    out = frame.copy()
    row = reproj_by_frame.get(frame_idx)
    hit = 0
    if frame_idx in hits.index:
        value = pd.to_numeric(hits.loc[frame_idx, "hit"], errors="coerce")
        hit = int(value) if pd.notna(value) else 0

    if row is not None:
        if np.isfinite([row["observed_X"], row["observed_Y"]]).all():
            obs = (int(round(row["observed_X"])), int(round(row["observed_Y"])))
            cv2.circle(out, obs, 11, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(out, obs, 3, (0, 255, 255), -1, cv2.LINE_AA)
        if np.isfinite([row["reprojected_X"], row["reprojected_Y"]]).all():
            proj = (int(round(row["reprojected_X"])), int(round(row["reprojected_Y"])))
            cv2.drawMarker(out, proj, (255, 0, 255), cv2.MARKER_CROSS, 18, 3, cv2.LINE_AA)
        if np.isfinite([row["observed_X"], row["observed_Y"], row["reprojected_X"], row["reprojected_Y"]]).all():
            cv2.line(out, obs, proj, (255, 255, 255), 1, cv2.LINE_AA)
        error = row["reprojection_error_px"]
        error_text = f"reprojection error: {error:.1f} px" if np.isfinite(error) else "reprojection error: n/a"
    else:
        error_text = "no 3D reconstruction"

    cv2.putText(out, f"frame {frame_idx}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, error_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if hit == 1:
        label, color = "HIT: bottom player", (0, 255, 0)
    elif hit == 2:
        label, color = "HIT: top player", (0, 165, 255)
    else:
        label, color = "", (255, 255, 255)
    if label:
        cv2.putText(out, label, (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(out, "yellow: observed 2D | magenta: reprojected 3D | white: pixel difference",
                (20, out.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_overlay_video(video_path, output_path, fps, reproj, hits):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    by_frame = {int(row["frame"]): row for _, row in reproj.iterrows()}
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_path}")
    print(f"Rendering reprojection overlay video: {total} frames at {fps:g} fps")
    try:
        for frame_idx in range(total):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(draw_overlay(frame, frame_idx, hits, by_frame))
            if frame_idx % 100 == 0:
                print(f"  frame {frame_idx}/{total - 1}")
    finally:
        cap.release()
        writer.release()


def save_error_plot(reproj, hits, output_path):
    data = reproj[np.isfinite(reproj["reprojection_error_px"])]
    fig, ax = plt.subplots(figsize=(13, 5.3))
    ax.plot(data["frame"], data["reprojection_error_px"], color="#1665a8", linewidth=1.5)
    ax.scatter(data["frame"], data["reprojection_error_px"], s=9, color="#1665a8", alpha=0.55)
    if not data.empty:
        ax.axhline(data["reprojection_error_px"].mean(), color="#d45500", linestyle="--", linewidth=1.4,
                   label=f"mean {data['reprojection_error_px'].mean():.1f} px")
        ax.axhline(data["reprojection_error_px"].median(), color="#238636", linestyle=":", linewidth=1.8,
                   label=f"median {data['reprojection_error_px'].median():.1f} px")
    hit_rows = hits[pd.to_numeric(hits["hit"], errors="coerce").fillna(0).astype(int) != 0]
    for _, hit in hit_rows.iterrows():
        ax.axvline(int(hit["frame"]), color="#a33a3a", alpha=0.24, linewidth=0.9)
    ax.set_xlabel("Video frame")
    ax.set_ylabel("2D reprojection error (pixels)")
    ax.set_title("Saved 3D trajectory reprojected onto TrackNetV2 detections")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_overlay_contact_sheet(video_path, reproj, hits, output_path):
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])].copy()
    if valid.empty:
        raise ValueError("No overlapping valid detections for the reprojection contact sheet")
    # Select different error levels and unique frames for a compact PPT figure.
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    selected = []
    err = valid["reprojection_error_px"].to_numpy()
    for q in quantiles:
        target = float(np.quantile(err, q))
        idx = int(np.argmin(np.abs(err - target)))
        frame = int(valid.iloc[idx]["frame"])
        if frame not in selected:
            selected.append(frame)

    by_frame = {int(row["frame"]): row for _, row in reproj.iterrows()}
    cap = cv2.VideoCapture(str(video_path))
    tiles = []
    try:
        for frame_idx in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                continue
            tile = draw_overlay(frame, frame_idx, hits, by_frame)
            tile = cv2.resize(tile, (640, 360), interpolation=cv2.INTER_AREA)
            tiles.append(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not tiles:
        raise RuntimeError("Could not read video frames for contact sheet")
    cols = 2
    rows = int(np.ceil(len(tiles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4.35 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, tile in zip(axes.flat, tiles):
        ax.imshow(tile)
    fig.suptitle("Observed and reprojected shuttle positions at representative frames", fontsize=17, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def court_lines_3d(ax):
    outline = np.array([[0, 0, 0], [COURT_W, 0, 0], [COURT_W, COURT_L, 0],
                        [0, COURT_L, 0], [0, 0, 0]], dtype=float)
    ax.plot(outline[:, 0], outline[:, 1], outline[:, 2], color="black", linewidth=1.4)
    ax.plot([0, COURT_W], [NET_Y, NET_Y], [NET_H, NET_H], color="#e07a00", linewidth=2.0)
    ax.plot([0, COURT_W], [NET_Y, NET_Y], [0, 0], color="#e07a00", linestyle="--", linewidth=1.0)
    ax.plot([0, 0], [NET_Y, NET_Y], [0, NET_H], color="#e07a00", linewidth=1.2)
    ax.plot([COURT_W, COURT_W], [NET_Y, NET_Y], [0, NET_H], color="#e07a00", linewidth=1.2)


def configure_3d_axes(ax, elevation=23, azimuth=-62):
    ax.set_xlim(0, COURT_W)
    # Display high MonoTrack Y (image-bottom side) at the near end, as in the
    # corrected rally visualization. This does not alter any data coordinates.
    ax.set_ylim(COURT_L, 0)
    ax.set_zlim(-0.5, 4.5)
    ax.set_xlabel("X width (m)")
    ax.set_ylabel("Y length (m; display reversed)")
    ax.set_zlabel("Z height (m)")
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_box_aspect((COURT_W, COURT_L, 5.0))
    ax.grid(True, alpha=0.22)


def save_3d_overview(recon, hits, output_path):
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    court_lines_3d(ax)
    groups = list(recon.groupby("shot_index", sort=True)) if "shot_index" in recon else [(0, recon)]
    cmap = plt.get_cmap("tab20", max(1, len(groups)))
    for idx, (shot_index, sdf) in enumerate(groups):
        sdf = sdf.sort_values("frame")
        ax.plot(sdf["X"], sdf["Y"], sdf["Z"], color=cmap(idx), linewidth=2.0, label=f"shot {shot_index}")
        ax.scatter([sdf.iloc[0]["X"]], [sdf.iloc[0]["Y"]], [sdf.iloc[0]["Z"]],
                   color=cmap(idx), marker="o", s=20)

    frame_to_row = recon.set_index(recon["frame"].astype(int))
    hit_rows = hits[pd.to_numeric(hits["hit"], errors="coerce").fillna(0).astype(int) != 0]
    jumps = []
    for _, hit in hit_rows.iterrows():
        frame = int(hit["frame"])
        before = frame_to_row.loc[frame - 1] if frame - 1 in frame_to_row.index else None
        after = frame_to_row.loc[frame] if frame in frame_to_row.index else None
        if before is not None:
            ax.scatter([before["X"]], [before["Y"]], [before["Z"]], color="black", marker="x", s=42)
        if after is not None:
            ax.scatter([after["X"]], [after["Y"]], [after["Z"]], color="black", marker="*", s=58)
        jump = np.nan
        if before is not None and after is not None:
            p0 = before[["X", "Y", "Z"]].to_numpy(dtype=float)
            p1 = after[["X", "Y", "Z"]].to_numpy(dtype=float)
            jump = float(np.linalg.norm(p1 - p0))
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                    color="black", linestyle=":", linewidth=1.0, alpha=0.75)
        jumps.append({"hit_frame": frame, "hit": int(hit["hit"]), "before_frame": frame - 1,
                      "after_frame": frame, "boundary_step_m": jump})
    configure_3d_axes(ax)
    ax.set_title("Baseline aligned 3D trajectory and hit-boundary samples\n× frame h−1; ★ frame h; dotted line shows adjacent-frame step")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(jumps)


def save_hit_local_trajectories(recon, hits, output_path):
    hit_rows = hits[pd.to_numeric(hits["hit"], errors="coerce").fillna(0).astype(int) != 0]
    frame_indexed = recon.copy()
    frame_indexed["frame"] = frame_indexed["frame"].astype(int)
    indexed = frame_indexed.set_index("frame")
    n = len(hit_rows)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(15, rows * 3.6))
    for panel, (_, hit) in enumerate(hit_rows.iterrows(), start=1):
        h = int(hit["frame"])
        player = int(hit["hit"])
        ax = fig.add_subplot(rows, cols, panel, projection="3d")
        window = indexed.loc[(indexed.index >= h - HIT_WINDOW) & (indexed.index <= h + HIT_WINDOW)].copy()
        before = window[window.index < h]
        after = window[window.index >= h]
        if not before.empty:
            ax.plot(before["X"], before["Y"], before["Z"], color="#1769aa", linewidth=2.2, marker="o", markersize=2)
        if not after.empty:
            ax.plot(after["X"], after["Y"], after["Z"], color="#e36c09", linewidth=2.2, marker="o", markersize=2)
        if h - 1 in indexed.index:
            prev = indexed.loc[h - 1]
            ax.scatter([prev["X"]], [prev["Y"]], [prev["Z"]], color="#1769aa", marker="x", s=45)
        if h in indexed.index:
            curr = indexed.loc[h]
            ax.scatter([curr["X"]], [curr["Y"]], [curr["Z"]], color="#e36c09", marker="*", s=55)
        player_name = "bottom" if player == 1 else "top"
        ax.set_title(f"hit {h} | {player_name} player\nframes [{h-HIT_WINDOW}, {h+HIT_WINDOW}]", fontsize=9)
        configure_3d_axes(ax, elevation=25, azimuth=-62)
        # Local bounds keep small discontinuities visible while retaining all
        # values in the requested frame window.
        if not window.empty:
            vals = window[["X", "Y", "Z"]].to_numpy(dtype=float)
            lo = np.nanmin(vals, axis=0)
            hi = np.nanmax(vals, axis=0)
            pad = np.maximum((hi - lo) * 0.25, np.array([0.15, 0.25, 0.15]))
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(hi[1] + pad[1], lo[1] - pad[1])
            ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
        ax.set_box_aspect((1.2, 2.0, 1.0))
        ax.set_xlabel("X", labelpad=-2, fontsize=7)
        ax.set_ylabel("Y", labelpad=-2, fontsize=7)
        ax.set_zlabel("Z", labelpad=-2, fontsize=7)
    legend = [Line2D([0], [0], color="#1769aa", marker="x", label="before hit (through h−1)"),
              Line2D([0], [0], color="#e36c09", marker="*", label="from hit frame h")]
    fig.legend(handles=legend, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("3D trajectory around each hit boundary (±5 video frames)", y=1.025, fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_jump_plot(jumps, output_path):
    valid = jumps[np.isfinite(jumps["boundary_step_m"])]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    if valid.empty:
        ax.text(0.5, 0.5, "No hits have reconstructed samples on both sides", ha="center", va="center")
    else:
        colors = ["#bd2c00" if val > 1.0 else "#2d7d46" for val in valid["boundary_step_m"]]
        bars = ax.bar(valid["hit_frame"].astype(str), valid["boundary_step_m"], color=colors)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.axhline(1.0, color="#bd2c00", linestyle="--", linewidth=1, label="1 m reference")
        ax.legend()
    ax.set_xlabel("Hit frame h")
    ax.set_ylabel("Distance between frame h−1 and h (m)")
    ax.set_title("Adjacent reconstructed 3D displacement at hit boundaries")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    parser.add_argument("--no-video", action="store_true", help="Create PPT figures and CSV only; skip overlay MP4")
    args = parser.parse_args()
    rally_dir = args.rally_dir
    paths, trajectory, hits, recon, court3d = load_inputs(rally_dir)
    reproj = project_saved_trajectory(court3d, trajectory, recon)

    # Keep frame indices explicit; this is the saved baseline mapping 29..452.
    frame_min = int(reproj["frame"].min())
    frame_max = int(reproj["frame"].max())
    hit_frames = [int(f) for f in hits.loc[pd.to_numeric(hits["hit"], errors="coerce").fillna(0).astype(int) != 0, "frame"]]
    print("Court3D calibration loaded from court.out; project_uv uses the saved court camera matrix.")
    print(f"Reconstruction rows: {len(reproj)}, frame range: {frame_min}..{frame_max}")
    print(f"Hit frames: {hit_frames}")
    valid = reproj[np.isfinite(reproj["reprojection_error_px"])]
    print(f"Valid reprojection observations: {len(valid)}")
    if not valid.empty:
        print("Reprojection error px: mean={:.3f}, median={:.3f}, max={:.3f}".format(
            valid["reprojection_error_px"].mean(), valid["reprojection_error_px"].median(),
            valid["reprojection_error_px"].max()))

    reproj_csv = rally_dir / "reprojection_error_diagnostics_baseline_aligned.csv"
    reproj.to_csv(reproj_csv, index=False)
    error_png = rally_dir / "reprojection_error_curve_baseline_aligned.png"
    contact_png = rally_dir / "reprojection_overlay_examples_baseline_aligned.png"
    overview_png = rally_dir / "3d_hit_boundary_overview_baseline_aligned.png"
    local_png = rally_dir / "3d_hit_boundary_local_trajectories_baseline_aligned.png"
    jump_png = rally_dir / "3d_hit_boundary_jump_distances_baseline_aligned.png"
    jumps = save_3d_overview(recon, hits, overview_png)
    save_hit_local_trajectories(recon, hits, local_png)
    save_jump_plot(jumps, jump_png)
    jumps.to_csv(rally_dir / "3d_hit_boundary_jumps_baseline_aligned.csv", index=False)
    save_error_plot(reproj, hits, error_png)
    save_overlay_contact_sheet(paths["video"], reproj, hits, contact_png)

    if not args.no_video:
        cap = cv2.VideoCapture(str(paths["video"]))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        cap.release()
        overlay_video = rally_dir / "reprojection_overlay_baseline_aligned.mp4"
        render_overlay_video(paths["video"], overlay_video, fps, reproj, hits)

    print("\nSaved PPT figures and diagnostics:")
    for path in [error_png, contact_png, overview_png, local_png, jump_png, reproj_csv,
                 rally_dir / "3d_hit_boundary_jumps_baseline_aligned.csv"]:
        print(" ", path)
    if not args.no_video:
        print(" ", overlay_video)
    if not jumps.empty:
        print("\nHit-boundary adjacent-frame displacement (m):")
        print(jumps.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
