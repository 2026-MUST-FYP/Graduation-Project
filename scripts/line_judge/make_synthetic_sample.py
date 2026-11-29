"""Generate a labelled three-case video to exercise the line-judge stage."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    fps, count, width, height = 21, 150, 640, 480
    cases = [
        {"name": "clear_inside", "start": 12, "impact_frame": 25,
         "impact_px": [300, 340], "expected": "IN"},
        {"name": "clear_outside", "start": 60, "impact_frame": 73,
         "impact_px": [300, 425], "expected": "OUT"},
        {"name": "on_baseline", "start": 108, "impact_frame": 121,
         "impact_px": [300, 402], "expected": "REVIEW"},
    ]
    points = {}
    for case in cases:
        for frame in range(case["start"], case["impact_frame"] + 1):
            points[frame] = (case["impact_px"][0],
                             case["impact_px"][1] - 12 * (case["impact_frame"] - frame))

    writer = cv2.VideoWriter(str(output / "judge_sample.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Cannot create MP4 video")
    for frame_idx in range(count):
        image = np.full((height, width, 3), (105, 60, 95), np.uint8)
        cv2.rectangle(image, (120, 90), (520, 400), (58, 142, 54), -1)
        cv2.rectangle(image, (120, 90), (520, 400), (245, 245, 245), 6)
        cv2.putText(image, "SYNTHETIC LINE JUDGE TEST", (105, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        if frame_idx in points:
            x, y = points[frame_idx]
            cv2.ellipse(image, (x, y), (5, 8), 0, 0, 360, (20, 20, 20), -1)
            cv2.ellipse(image, (x, y), (3, 6), 0, 0, 360, (255, 255, 255), -1)
        writer.write(image)
    writer.release()

    with (output / "judge_sample_ball.csv").open("w", newline="", encoding="utf-8") as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(["Frame", "Visibility", "X", "Y"])
        for frame_idx in range(count):
            if frame_idx in points:
                x, y = points[frame_idx]
                csv_writer.writerow([frame_idx, 1, x, y])
            else:
                csv_writer.writerow([frame_idx, 0, 0, 0])

    expected = {"synthetic": True, "court_points": "120,90,520,90,520,400,120,400",
                "court_mode": "doubles", "cases": cases,
                "purpose": "Tests line-judge logic with known coordinates; does not measure TrackNet or real-match accuracy."}
    (output / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    print(output / "judge_sample.mp4")


if __name__ == "__main__":
    main()
