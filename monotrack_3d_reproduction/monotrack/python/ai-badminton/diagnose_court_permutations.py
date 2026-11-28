
"""
Exhaustively diagnose court.out corner permutations for one real MonoTrack rally.

Read-only for all annotation inputs. This script does not modify court.out,
hits.csv, trajectory.csv, or pose CSVs. It tests all 24 raw four-corner orders by
passing them through the original MonoTrack court_points_to_corners_and_poles()
and Court3D code, then scores foot->court mappings and corner mappings.
"""

import argparse
import itertools
import sys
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
LABEL_ORDER_FROM_CURRENT_FILE = ["LL", "LR", "UL", "UR"]
UNIT_CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)


def import_monotrack_geometry():
    try:
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    except ModuleNotFoundError as exc:
        if exc.name != "ipywidgets":
            raise
        sys.modules["ipywidgets"] = types.SimpleNamespace(Textarea=lambda *args, **kwargs: None)
        from ai_badminton.court import read_court, court_points_to_corners_and_poles
    from ai_badminton.pose import Pose, read_player_poses
    from ai_badminton.rally_reconstructor import Court3D
    return read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Court3D


def unicode_imwrite(path, image):
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    encoded.tofile(str(path))


def read_video_frame(video_path, frame_idx):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame_idx}")
    return frame


def hit_frames(hits):
    return [(i, int(v)) for i, v in enumerate(hits["hit"].tolist()) if int(v) > 0]


def pose_base(Pose, pose_df, frame):
    pose = Pose()
    pose.init_from_kparray(pose_df.iloc[frame].tolist())
    return pose.get_base().copy()


def project(court3d, xyz):
    uv = court3d.project_uv(np.array(xyz, dtype=float))
    return tuple(np.round(uv).astype(int))


def draw_point_outline(image, points, edges, color, thickness=2):
    pts = np.array(points, dtype=np.int32)
    for a, b in edges:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, thickness)


def draw_projected_court(image, court3d):
    boundary_color = (0, 255, 0)
    inner_color = (255, 255, 0)
    net_color = (0, 128, 255)
    boundary = [[0, 0, 0], [COURT_W, 0, 0], [COURT_W, COURT_L, 0], [0, COURT_L, 0], [0, 0, 0]]
    for a, b in zip(boundary, boundary[1:]):
        cv2.line(image, project(court3d, a), project(court3d, b), boundary_color, 2)
    y_lines = [0, 2.5/44*COURT_L, 15.5/44*COURT_L, NET_Y, COURT_L-15.5/44*COURT_L, COURT_L-2.5/44*COURT_L, COURT_L]
    x_lines = [0, 1.5/20*COURT_W, COURT_W/2, COURT_W-1.5/20*COURT_W, COURT_W]
    for y in y_lines:
        cv2.line(image, project(court3d, [0, y, 0]), project(court3d, [COURT_W, y, 0]), net_color if abs(y-NET_Y) < 1e-9 else inner_color, 1)
    for x in x_lines:
        cv2.line(image, project(court3d, [x, 0, 0]), project(court3d, [x, COURT_L, 0]), inner_color, 1)
    cv2.line(image, project(court3d, [0, NET_Y, 0]), project(court3d, [0, NET_Y, 1.55]), net_color, 3)
    cv2.line(image, project(court3d, [COURT_W, NET_Y, 0]), project(court3d, [COURT_W, NET_Y, 1.55]), net_color, 3)
    cv2.line(image, project(court3d, [0, NET_Y, 1.55]), project(court3d, [COURT_W, NET_Y, 1.55]), net_color, 3)


def draw_text(image, text, xy, color=(255, 255, 255), scale=0.55, thickness=1):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(image, str(text), (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def out_amount(x, y):
    dx = max(0.0 - x, x - COURT_W, 0.0)
    dy = max(0.0 - y, y - COURT_L, 0.0)
    return dx + dy


def corner_assignment_stats(corner_uv_by_label):
    uv_values = np.array([corner_uv_by_label[label] for label in ["LL", "LR", "UL", "UR"]], dtype=float)
    if not np.isfinite(uv_values).all():
        return np.inf, 0, {}
    distances = np.linalg.norm(uv_values[:, None, :] - UNIT_CORNERS[None, :, :], axis=2)
    best_error = np.inf
    best_perm = None
    for perm in itertools.permutations(range(4)):
        err = sum(distances[i, perm[i]] for i in range(4))
        if err < best_error:
            best_error = err
            best_perm = perm
    assigned = {label: tuple(UNIT_CORNERS[best_perm[i]]) for i, label in enumerate(["LL", "LR", "UL", "UR"])}
    close_count = int(sum(np.linalg.norm(uv_values[i] - UNIT_CORNERS[best_perm[i]]) < 1e-3 for i in range(4)))
    return float(best_error), close_count, assigned


def evaluate_permutation(labels_perm, physical_points, poles, funcs, poses, hits):
    court_points_to_corners_and_poles, Pose, Court3D = funcs
    raw_pts = [physical_points[label] for label in labels_perm] + [poles[0], poles[1]]
    try:
        corners, pole_tips = court_points_to_corners_and_poles(raw_pts)
        court3d = Court3D(corners, pole_tips)
        finite_projection = bool(np.isfinite(court3d.camProj).all())
    except Exception as exc:
        return {"perm": labels_perm, "ok": False, "exception": repr(exc)}

    corner_uv = {}
    for label, point in physical_points.items():
        try:
            uv = court3d.pixel_to_court(point)
            corner_uv[label] = (float(uv[0]), float(uv[1]))
        except Exception:
            corner_uv[label] = (np.nan, np.nan)
    corner_error, corner_close_count, assigned_unit = corner_assignment_stats(corner_uv)

    rows = []
    in_x = in_y = in_court = half_ok = finite_foot = 0
    total_out_amount = 0.0
    for frame, player_id in hit_frames(hits):
        base = pose_base(Pose, poses[player_id - 1], frame)
        uv = court3d.pixel_to_court(base)
        x = float(uv[0] * COURT_W)
        y = float(uv[1] * COURT_L)
        finite = bool(np.isfinite([x, y]).all())
        if finite:
            finite_foot += 1
        x_ok = finite and 0 <= x <= COURT_W
        y_ok = finite and 0 <= y <= COURT_L
        court_ok = x_ok and y_ok
        if x_ok:
            in_x += 1
        if y_ok:
            in_y += 1
        if court_ok:
            in_court += 1
        if player_id == 1:
            half = finite and y > NET_Y
        else:
            half = finite and y < NET_Y
        if half:
            half_ok += 1
        total_out_amount += out_amount(x, y) if finite else 1e6
        rows.append({
            "frame": frame,
            "player": player_id,
            "foot_x": float(base[0]),
            "foot_y": float(base[1]),
            "court_X": x,
            "court_Y": y,
            "in_court": court_ok,
            "half_ok": half,
        })

    n_hits = len(rows)
    # All valid homographies map the four construction points to unit-square
    # corners up to floating-point noise. Therefore corner_close_count is used
    # as a validity gate, while foot in-court and half-court consistency drive
    # the ranking.
    score_tuple = (
        int(finite_projection),
        corner_close_count,
        in_court,
        half_ok,
        in_x,
        in_y,
        -total_out_amount,
        -corner_error,
    )
    return {
        "perm": labels_perm,
        "ok": True,
        "raw_pts": raw_pts,
        "corners": corners,
        "pole_tips": pole_tips,
        "court3d": court3d,
        "finite_projection": finite_projection,
        "corner_uv": corner_uv,
        "corner_error": corner_error,
        "corner_close_count": corner_close_count,
        "assigned_unit": assigned_unit,
        "n_hits": n_hits,
        "finite_foot": finite_foot,
        "in_x": in_x,
        "in_y": in_y,
        "in_court": in_court,
        "half_ok": half_ok,
        "total_out_amount": total_out_amount,
        "score_tuple": score_tuple,
        "foot_rows": rows,
    }


def print_result(rank, result):
    perm = result["perm"]
    print()
    print(f"Rank {rank}: raw pts[0:4] = {perm}")
    if not result.get("ok"):
        print("  FAILED:", result.get("exception"))
        return
    print("  corners after court_points_to_corners() = [pts[1], pts[2], pts[0], pts[3]] =", [perm[1], perm[2], perm[0], perm[3]])
    print("  mapped-corners display outline: 0->1->3->2->0")
    print("  finite projection:", result["finite_projection"])
    print("  corner close count:", result["corner_close_count"], "/ 4")
    print("  corner unit-square assignment error:", f"{result['corner_error']:.6g}")
    for label in ["LL", "LR", "UL", "UR"]:
        uv = result["corner_uv"][label]
        assigned = result["assigned_unit"].get(label)
        print(f"    {label} -> ({uv[0]:.6f}, {uv[1]:.6f}) nearest/unit assignment {assigned}")
    print("  foot X in range:", result["in_x"], "/", result["n_hits"])
    print("  foot Y in range:", result["in_y"], "/", result["n_hits"])
    print("  foot in court:", result["in_court"], "/", result["n_hits"])
    print("  bottom/top half consistency:", result["half_ok"], "/", result["n_hits"])
    print("  total foot out-of-bound amount:", f"{result['total_out_amount']:.6f}")


def save_overlay(rally_dir, rank, result, physical_points, poles, first_hit_frame):
    img = read_video_frame(rally_dir / "video.mp4", first_hit_frame)
    overlay = img.copy()
    draw_projected_court(overlay, result["court3d"])
    draw_point_outline(overlay, result["corners"], MAPPED_CORNERS_OUTLINE, (255, 0, 255), 2)
    colors = {"LL": (255, 0, 255), "LR": (0, 255, 255), "UL": (255, 128, 0), "UR": (0, 128, 255)}
    for label, pt in physical_points.items():
        p = (int(round(pt[0])), int(round(pt[1])))
        cv2.circle(overlay, p, 7, colors[label], -1)
        draw_text(overlay, label, (p[0]+8, p[1]-8), colors[label], scale=0.65, thickness=2)
    for i, pt in enumerate(poles):
        p = (int(round(pt[0])), int(round(pt[1])))
        cv2.circle(overlay, p, 7, (255, 255, 255), -1)
        draw_text(overlay, f"pole{i}", (p[0]+8, p[1]-8), (255,255,255), scale=0.6, thickness=2)
    draw_text(overlay, f"rank {rank}: raw pts[0:4]={result['perm']}", (14, 28), (255,255,255), scale=0.7, thickness=2)
    draw_text(overlay, "mapped corners outline: 0-1-3-2-0", (14, 84), (255,255,255), scale=0.6, thickness=2)
    draw_text(overlay, f"in_court={result['in_court']}/{result['n_hits']} half={result['half_ok']}/{result['n_hits']} out={result['total_out_amount']:.3f}", (14, 56), (255,255,255), scale=0.65, thickness=2)
    path = rally_dir / f"court_perm_rank{rank}.png"
    unicode_imwrite(path, overlay)
    print("  saved overlay:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rally_dir", nargs="?", type=Path, default=DEFAULT_RALLY_DIR)
    args = parser.parse_args()
    rally_dir = args.rally_dir

    read_court, court_points_to_corners_and_poles, Pose, read_player_poses, Court3D = import_monotrack_geometry()
    court_pts = read_court(str(rally_dir / "court.out"))
    hits = pd.read_csv(rally_dir / "hits.csv")
    poses = read_player_poses(str(rally_dir / "rally"))

    # Important assumption for this diagnostic: the current court.out first four points
    # are interpreted only as physical identities LL, LR, UL, UR. Their raw order is
    # not assumed to be correct; all 24 raw write orders are tested below.
    physical_points = {label: court_pts[i] for i, label in enumerate(LABEL_ORDER_FROM_CURRENT_FILE)}
    poles = [court_pts[4], court_pts[5]]
    funcs = (court_points_to_corners_and_poles, Pose, Court3D)

    print("Loaded physical corner identities from current court.out first four rows:")
    for label in ["LL", "LR", "UL", "UR"]:
        p = physical_points[label]
        print(f"  {label}: ({p[0]:.3f}, {p[1]:.3f})")
    print("Pole order held fixed:")
    print(f"  pole_left/current pts[4]: ({poles[0][0]:.3f}, {poles[0][1]:.3f})")
    print(f"  pole_right/current pts[5]: ({poles[1][0]:.3f}, {poles[1][1]:.3f})")
    print("Testing all 24 raw corner permutations through original MonoTrack mapping.")

    results = []
    for perm in itertools.permutations(["LL", "LR", "UL", "UR"]):
        results.append(evaluate_permutation(perm, physical_points, poles, funcs, poses, hits))
    results.sort(key=lambda r: r.get("score_tuple", (-999,)), reverse=True)

    summary_rows = []
    for rank, result in enumerate(results, start=1):
        print_result(rank, result)
        if result.get("ok"):
            summary_rows.append({
                "rank": rank,
                "raw_pts_order": " ".join(result["perm"]),
                "corners_after_source_mapping": " ".join([result["perm"][1], result["perm"][2], result["perm"][0], result["perm"][3]]),
                "finite_projection": result["finite_projection"],
                "corner_close_count": result["corner_close_count"],
                "corner_error": result["corner_error"],
                "in_x": result["in_x"],
                "in_y": result["in_y"],
                "in_court": result["in_court"],
                "half_ok": result["half_ok"],
                "total_out_amount": result["total_out_amount"],
            })

    summary = pd.DataFrame(summary_rows)
    summary_path = rally_dir / "court_permutation_diagnostic_summary.csv"
    summary.to_csv(summary_path, index=False)
    print()
    print("Saved permutation summary CSV:", summary_path)

    first_hit = hit_frames(hits)[0][0]
    for rank, result in enumerate([r for r in results if r.get("ok")][:3], start=1):
        save_overlay(rally_dir, rank, result, physical_points, poles, first_hit)

    best = results[0]
    print()
    print("Best candidate recommendation")
    print("  raw court.out pts[0:4] order:", best["perm"])
    print("  after source court_points_to_corners():", [best["perm"][1], best["perm"][2], best["perm"][0], best["perm"][3]])
    print("  foot in court:", best["in_court"], "/", best["n_hits"])
    print("  bottom/top half consistency:", best["half_ok"], "/", best["n_hits"])
    print("  total out amount:", best["total_out_amount"])
    print("  Inspect court_perm_rank1.png before changing court.out.")


if __name__ == "__main__":
    main()
