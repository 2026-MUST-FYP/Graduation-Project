"""Audit clip integrity and mark possible broadcast cuts after the last shot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset', type=Path, default=ROOT / 'data/candidates')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/data_review')
args = parser.parse_args()
DATASET = args.dataset.resolve()
OUTPUT = args.output_dir.resolve()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (DATASET / "candidates.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    court = np.array([[408, 309], [867, 307], [973, 669], [307, 671]], np.float32)
    real = np.array([[0, 0], [6.10, 0], [6.10, 13.40], [0, 13.40]], np.float32)
    h = cv2.getPerspectiveTransform(real, court)
    singles = np.array([[0.46, 0], [5.64, 0], [5.64, 13.40], [0.46, 13.40]], np.float32)
    singles = cv2.perspectiveTransform(singles[None], h)[0]
    results = []
    for row in rows:
        cap = cv2.VideoCapture(str(DATASET / row["video_file"]))
        previous = None
        cuts = []
        frames = 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, image = cap.read()
            if not ok:
                break
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 90))
            if previous is not None:
                difference = np.mean(np.abs(gray.astype(np.int16) - previous.astype(np.int16)))
                if difference > 30:
                    cuts.append(frames)
            previous = gray
            frames += 1
        cap.release()
        distance = cv2.pointPolygonTest(
            singles, (float(row["shuttleset_landing_x"]), float(row["shuttleset_landing_y"])), True)
        post_hit_cuts = [cut for cut in cuts if cut > 150]
        results.append({
            "sample_id": row["sample_id"], "width": width, "height": height,
            "fps": round(fps, 3), "frames": frames,
            "first_post_hit_cut_frame": post_hit_cuts[0] if post_hit_cuts else "",
            "all_cut_frames": ";".join(map(str, cuts)),
            "shuttleset_target_signed_distance_to_singles_line_px": round(distance, 1),
            "note": "Line distance is from approximate ShuttleSet destination, not measured cork contact.",
        })
    with (OUTPUT / "clip_audit.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Audited {len(results)} clips; {sum(r['frames'] == 350 for r in results)} have 350 frames")


if __name__ == "__main__":
    main()
