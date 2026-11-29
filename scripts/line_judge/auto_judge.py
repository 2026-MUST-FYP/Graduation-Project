"""Conservative single-camera landing candidates and court-line decisions.

TrackNet coordinates describe the shuttle in the image, not its ground contact
point. A verdict is emitted only after a terminal descent near the court; close
calls remain REVIEW because the cork contact point is not measured here.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


COURT_WIDTH_M = 6.10
COURT_LENGTH_M = 13.40
SINGLES_INSET_M = 0.46


def parse_points(value):
    vals = [float(part.strip()) for part in value.split(",")]
    if len(vals) != 8:
        raise ValueError("--court-points needs eight numbers: TL,TR,BR,BL")
    pts = np.asarray(vals, dtype=np.float32).reshape(4, 2)
    if not cv2.isContourConvex(pts):
        raise ValueError("Court points must form a convex quadrilateral")
    return pts


def court_polygon(corners, mode):
    if mode == "doubles":
        return corners.copy()
    dst = np.asarray([[0, 0], [COURT_WIDTH_M, 0],
                      [COURT_WIDTH_M, COURT_LENGTH_M], [0, COURT_LENGTH_M]],
                     dtype=np.float32)
    inv_h = cv2.getPerspectiveTransform(dst, corners)
    singles = np.asarray([[SINGLES_INSET_M, 0],
                          [COURT_WIDTH_M - SINGLES_INSET_M, 0],
                          [COURT_WIDTH_M - SINGLES_INSET_M, COURT_LENGTH_M],
                          [SINGLES_INSET_M, COURT_LENGTH_M]], dtype=np.float32)
    return cv2.perspectiveTransform(singles[None], inv_h)[0]


def load_track(path, frame_count):
    points = [None] * frame_count
    with open(path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            try:
                i = int(float(row["Frame"]))
                if 0 <= i < frame_count and int(float(row["Visibility"])):
                    x, y = float(row["X"]), float(row["Y"])
                    if np.isfinite(x) and np.isfinite(y):
                        points[i] = (x, y)
            except (KeyError, TypeError, ValueError):
                continue
    return points


def median_background(video, sample_count=25):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"Cannot read video: {video}")
    frames = []
    for i in np.linspace(0, total - 1, min(sample_count, total), dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"No decodable frames: {video}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8), total


def inward_normal(a, b, centroid):
    tangent = np.asarray(b, dtype=float) - a
    normal = np.asarray([-tangent[1], tangent[0]], dtype=float)
    normal /= max(np.linalg.norm(normal), 1e-9)
    if np.dot(centroid - a, normal) < 0:
        normal *= -1
    return normal


def line_edges(background, a, b, centroid, near_t=0.5):
    """Sample a small neighbourhood of one projected line at the candidate."""
    normal = inward_normal(a, b, centroid)
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    edge_map = cv2.Canny(cv2.cvtColor(background, cv2.COLOR_BGR2GRAY), 70, 150)
    offsets = np.arange(-18, 19)
    ts = np.linspace(max(0.08, near_t - 0.18), min(0.92, near_t + 0.18), 45)
    white = np.zeros(len(offsets), dtype=float)
    edges = np.zeros(len(offsets), dtype=float)
    h, w = background.shape[:2]
    for t in ts:
        center = a + t * (b - a)
        xy = np.rint(center + offsets[:, None] * normal).astype(int)
        good = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        pix = hsv[np.clip(xy[:, 1], 0, h - 1), np.clip(xy[:, 0], 0, w - 1)]
        white += good & (pix[:, 1] < 70) & (pix[:, 2] > 210)
        edges += good & (edge_map[np.clip(xy[:, 1], 0, h - 1),
                                 np.clip(xy[:, 0], 0, w - 1)] > 0)
    white /= len(ts)
    edges /= len(ts)
    active = white >= 0.4
    runs = []
    start = None
    for i, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if 1 <= i - start <= 13:
                lo, hi = int(offsets[start]), int(offsets[i - 1])
                if lo <= 16 and hi >= -16:
                    edge_support = float(np.max(edges[max(0, start - 3):
                                                       min(len(edges), i + 3)]))
                    score = float(np.mean(white[start:i])) + 0.2 * edge_support
                    runs.append((abs((lo + hi) / 2), -score, lo, hi, edge_support))
            start = None
    if not runs:
        return {"found": False, "outer_px": -2.0, "inner_px": 2.0,
                "edge_support": 0.0}
    _, _, lo, hi, support = min(runs)
    return {"found": True, "outer_px": float(lo - 0.5),
            "inner_px": float(hi + 0.5), "edge_support": round(support, 3)}


def candidate_events(track, polygon, fps, max_outside_px=55):
    """Find descending trajectories that stop, disappear, or turn upward."""
    events = []
    contour = polygon.astype(np.float32)
    last_event = -100
    for i in range(10, len(track) - 4):
        current = track[i]
        if current is None or i - last_event < max(10, int(fps * 0.45)):
            continue
        court_distance = cv2.pointPolygonTest(contour, current, True)
        if court_distance < -max_outside_px:
            continue
        previous = []
        for j in range(max(0, i - 12), i + 1):
            if track[j] is not None:
                previous.append((j, np.asarray(track[j], dtype=float)))
        if len(previous) < 8:
            continue
        # Nonoverlap TrackNet may repeat one coordinate for four frames.
        motion = [previous[0]]
        for item in previous[1:]:
            if np.linalg.norm(item[1] - motion[-1][1]) >= 3:
                motion.append(item)
        if len(motion) < 3:
            continue
        steps = []
        for (j0, p0), (j1, p1) in zip(motion, motion[1:]):
            dt = j1 - j0
            displacement = float(np.linalg.norm(p1 - p0))
            if displacement > 75 * dt + 12:
                break
            steps.append((dt, displacement, float(p1[1] - p0[1])))
        if len(steps) != len(motion) - 1:
            continue
        descent = float(motion[-1][1][1] - motion[0][1][1])
        if descent < 35 or sum(dy > 3 for _, _, dy in steps) < 2:
            continue
        future = track[i + 1:i + 7]
        missing = sum(p is None for p in future)
        close = sum(p is not None and np.linalg.norm(np.asarray(p) - current) < 8
                    for p in future)
        up = any(p is not None and p[1] < current[1] - 20 for p in future[:4])
        disappeared = future[0] is None and missing >= 4
        stopped = all(p is not None and
                      np.linalg.norm(np.asarray(p) - current) < 8
                      for p in future[:4])
        reversed_up = up and future[0] is not None and all(
            p is None or p[1] <= current[1] + 3 for p in future[:4])
        if not (disappeared or stopped or reversed_up):
            continue
        # Reject a coordinate that occurs as a persistent static false positive.
        if close >= 4 and sum(p is not None and
                              np.linalg.norm(np.asarray(p) - current) < 8
                              for p in track[i + 7:i + 22]) >= 9:
            continue
        cue = "disappearance" if disappeared else ("reversal" if reversed_up else "stop")
        events.append({"frame": i, "time_s": round(i / fps, 3),
                       "point_px": [round(current[0], 1), round(current[1], 1)],
                       "descent_px": round(descent, 1), "cue": cue,
                       "court_distance_px": round(court_distance, 1)})
        last_event = i
    return events


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    return frame if ok else None


def visual_contact_evidence(cap, frame_index, point, frame_count):
    """Check whether a candidate is distinguishable from its local background.

    This rejects a static printed logo; visible change alone does not prove
    cork-ground contact, so all downstream verdicts remain provisional.
    """
    frame = read_frame(cap, frame_index)
    if frame is None:
        return {"status": "frame_unavailable", "same_scene_refs": 0}, None
    refs = []
    for delta in (-12, -8, -5, 5, 8, 12):
        index = frame_index + delta
        if not 0 <= index < frame_count:
            continue
        other = read_frame(cap, index)
        if other is None:
            continue
        # Exclude neighbouring frames from a different shot or replay.
        small_a = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        small_b = cv2.resize(other, (160, 90), interpolation=cv2.INTER_AREA)
        if np.mean(cv2.absdiff(small_a, small_b)) < 28:
            refs.append(other)
    if len(refs) < 3:
        return {"status": "scene_change_or_insufficient_frames",
                "same_scene_refs": len(refs)}, frame
    x, y = (int(round(v)) for v in point)
    radius = 7
    h, w = frame.shape[:2]
    if x - radius < 0 or y - radius < 0 or x + radius >= w or y + radius >= h:
        return {"status": "point_near_image_edge", "same_scene_refs": len(refs)}, frame
    patch = frame[y-radius:y+radius+1, x-radius:x+radius+1].astype(np.int16)
    ref_patches = [item[y-radius:y+radius+1, x-radius:x+radius+1]
                   for item in refs]
    local_background = np.median(np.stack(ref_patches), axis=0)
    difference = np.abs(patch - local_background)
    mean_change = float(difference.mean())
    changed_fraction = float((difference.max(axis=2) > 15).mean())
    status = "static_background" if mean_change < 2 and changed_fraction < 0.02 else "visual_change"
    return {"status": status, "same_scene_refs": len(refs),
            "mean_abs_change": round(mean_change, 3),
            "changed_pixel_fraction": round(changed_fraction, 3)}, frame


def judge_point(point, polygon, background, uncertainty_px=8):
    point = np.asarray(point, dtype=float)
    centroid = polygon.mean(axis=0)
    edges = []
    for i in range(4):
        a, b = polygon[i], polygon[(i + 1) % 4]
        t = float(np.clip(np.dot(point - a, b - a) /
                          max(np.dot(b - a, b - a), 1e-9), 0.0, 1.0))
        normal = inward_normal(a, b, centroid)
        distance = float(np.dot(point - a, normal))
        stripe = line_edges(background, a, b, centroid, t)
        edges.append({"side": ["far_baseline", "right_sideline",
                                "near_baseline", "left_sideline"][i],
                      "distance_px": round(distance, 2),
                      "segment_distance_px": round(float(np.linalg.norm(point - (a + t * (b - a)))), 2),
                      "outer_margin_px": round(distance - stripe["outer_px"], 2) if stripe["found"] else None,
                      **stripe})
    nearest = min(edges, key=lambda e: e["segment_distance_px"])
    if not nearest["found"]:
        verdict = "REVIEW"
    elif any(e["found"] and e["distance_px"] < e["outer_px"] - uncertainty_px
             for e in edges):
        verdict = "OUT"
    elif any(not e["found"] and e["distance_px"] <= 18 + uncertainty_px
             for e in edges):
        verdict = "REVIEW"
    elif all(e["distance_px"] >= e["outer_px"] + uncertainty_px
             for e in edges if e["found"]):
        # The painted white stripe is IN: measure from its outer edge.
        verdict = "IN"
    else:
        verdict = "REVIEW"
    return verdict, nearest, edges


def write_event_review(frame, polygon, event, uncertainty_px, path):
    canvas = frame.copy()
    cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True,
                  (0, 255, 255), 2, cv2.LINE_AA)
    nearest = event.get("nearest_line")
    if nearest and nearest["found"]:
        side = ["far_baseline", "right_sideline", "near_baseline", "left_sideline"].index(nearest["side"])
        a, b = polygon[side], polygon[(side + 1) % 4]
        normal = inward_normal(a, b, polygon.mean(axis=0))
        outer = np.rint(np.stack((a, b)) + nearest["outer_px"] * normal).astype(np.int32)
        cv2.line(canvas, tuple(outer[0]), tuple(outer[1]), (0, 0, 255), 2, cv2.LINE_AA)
    x, y = (int(round(v)) for v in event["point_px"])
    cv2.circle(canvas, (x, y), max(2, int(round(uncertainty_px))), (0, 255, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(canvas, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
    label = f'frame {event["frame"]}: {event["verdict"]} / {event["visual_evidence"]["status"]}'
    cv2.rectangle(canvas, (8, 8), (min(canvas.shape[1] - 8, 820), 40), (0, 0, 0), -1)
    cv2.putText(canvas, label, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def write_preview(background, polygon, events, calibration, path):
    canvas = background.copy()
    cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True,
                  (0, 255, 255), 2, cv2.LINE_AA)
    centroid = polygon.mean(axis=0)
    for item in calibration:
        a, b = polygon[item["side_index"]], polygon[(item["side_index"] + 1) % 4]
        normal = inward_normal(a, b, centroid)
        if not item["found"]:
            continue
        center = a + item["sample_t"] * (b - a)
        outer = tuple(np.rint(center + item["outer_px"] * normal).astype(int))
        inner = tuple(np.rint(center + item["inner_px"] * normal).astype(int))
        cv2.circle(canvas, outer, 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, inner, 5, (255, 255, 0), -1, cv2.LINE_AA)
    for event in events:
        x, y = map(int, event["point_px"])
        cv2.circle(canvas, (x, y), 9, (0, 0, 255), 2, cv2.LINE_AA)
    if events:
        shown = events[:8]
        cv2.rectangle(canvas, (8, 44), (270, 58 + 22 * len(shown)),
                      (10, 10, 10), -1)
        for index, event in enumerate(shown):
            label = f'frame {event["frame"]}: {event["verdict"]}'
            cv2.putText(canvas, label, (18, 67 + 22 * index),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--ball-csv", required=True)
    parser.add_argument("--court-points", required=True)
    parser.add_argument("--court-mode", choices=("singles", "doubles"), default="singles")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ball-uncertainty-px", type=float, default=6,
                        help="assumed ball-point margin in source-video pixels")
    parser.add_argument("--line-uncertainty-px", type=float, default=2,
                        help="assumed white-line edge margin in source-video pixels")
    parser.add_argument("--uncertainty-px", type=float, default=None,
                        help="optional override of the combined margin")
    args = parser.parse_args()
    if any(value is not None and value < 0 for value in
           (args.ball_uncertainty_px, args.line_uncertainty_px, args.uncertainty_px)):
        parser.error("uncertainty margins must be nonnegative")
    uncertainty_px = (args.uncertainty_px if args.uncertainty_px is not None else
                      args.ball_uncertainty_px + args.line_uncertainty_px)
    background, count = median_background(args.video)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        parser.error("Could not determine video FPS")
    polygon = court_polygon(parse_points(args.court_points), args.court_mode)
    track = load_track(args.ball_csv, count)
    centroid = polygon.mean(axis=0)
    calibration = []
    for side in range(4):
        a, b = polygon[side], polygon[(side + 1) % 4]
        for t in (0.2, 0.5, 0.8):
            calibration.append({"side_index": side, "sample_t": t,
                                **line_edges(background, a, b, centroid, t)})
    events = candidate_events(track, polygon, fps)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for event in events:
        evidence, event_frame = visual_contact_evidence(
            cap, event["frame"], event["point_px"], count)
        if event_frame is None:
            geometric_verdict, nearest, edge_data = "REVIEW", None, []
        else:
            geometric_verdict, nearest, edge_data = judge_point(
                event["point_px"], polygon, event_frame, uncertainty_px)
        reasons = []
        if evidence["status"] != "visual_change":
            reasons.append(evidence["status"])
        if nearest is None or not nearest["found"]:
            reasons.append("nearest_white_line_not_found")
        if geometric_verdict == "REVIEW" and not reasons:
            reasons.append("within_uncertainty_or_line_incomplete")
        event["geometric_verdict"] = geometric_verdict
        event["verdict"] = "REVIEW" if reasons else geometric_verdict
        event["review_reasons"] = reasons
        event["provisional"] = True
        event["contact_frame_status"] = "candidate_only"
        event["visual_evidence"] = evidence
        event["nearest_line"] = nearest
        event["line_edges"] = edge_data
        if event_frame is not None:
            write_event_review(event_frame, polygon, event, uncertainty_px,
                               output / f'candidate_frame_{event["frame"]}.jpg')
    cap.release()
    report = {"video": str(args.video), "ball_csv": str(args.ball_csv),
              "court_mode": args.court_mode, "fps": fps,
              "frames": count, "visible_frames": sum(p is not None for p in track),
              "uncertainty_px": uncertainty_px,
              "uncertainty_components_px": {
                  "ball_point": args.ball_uncertainty_px,
                  "line_edge": args.line_uncertainty_px,
                  "manual_override": args.uncertainty_px,
              },
              "verdicts_are_provisional": True,
              "method": "terminal 2D descent + local visual change + event-frame white-line edges + uncertainty margin",
              "limitation": "A single camera and TrackNet center do not confirm cork-ground contact; all verdicts are provisional and close or unsupported calls are REVIEW.",
              "line_calibration": calibration,
              "candidates": events}
    report_path = output / "line_judge_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    write_preview(background, polygon, events, calibration,
                  output / "court_line_preview.png")
    print(f"[LINE JUDGE] {len(events)} candidate(s); report={report_path}")
    for event in events:
        print(f"  frame {event['frame']}: {event['verdict']} at {event['point_px']} ({event['cue']})")


if __name__ == "__main__":
    main()
