"""Create frame sheets for human review; these are not ground-truth labels."""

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
SHEETS = OUTPUT / "review_sheets"


def read_frame(cap: cv2.VideoCapture, frame_number: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    return frame if success else None


def crop_with_pad(image, cx: int, cy: int, w: int = 300, h: int = 220):
    padded = cv2.copyMakeBorder(image, h, h, w, w, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    return padded[cy + h - h // 2:cy + h + h // 2,
                  cx + w - w // 2:cx + w + w // 2]


def main() -> None:
    SHEETS.mkdir(parents=True, exist_ok=True)
    with (DATASET / "candidates.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        cap = cv2.VideoCapture(str(DATASET / row["video_file"]))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total == 0 or abs(fps - 25) > 0.1:
            raise RuntimeError(f"Unreadable or unexpected video: {row['video_file']}")
        target_x = int(float(row["shuttleset_landing_x"]))
        target_y = int(float(row["shuttleset_landing_y"]))
        tiles = []
        # Last hit is at local second 6. Review up to ~6 seconds after it.
        for n in range(125, 301, 5):
            frame = read_frame(cap, n)
            if frame is None:
                raise RuntimeError(f"Frame {n} missing: {row['video_file']}")
            roi = crop_with_pad(frame, target_x, target_y)
            roi = cv2.resize(roi, (450, 330), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(roi, (0, 0), (450, 30), (0, 0, 0), -1)
            cv2.putText(roi, f"frame {n:03d}, +{n / fps - 6:+.2f}s",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(roi)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[-1]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(SHEETS / f"{row['sample_id']}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cap.release()
    print(f"Created {len(rows)} review sheets in {SHEETS}")


if __name__ == "__main__":
    main()
