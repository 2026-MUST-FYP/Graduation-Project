import argparse
from pathlib import Path
import csv
import json
import sys

import cv2

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description='Controlled synthetic shuttle tracks on the bundled real-court background')
parser.add_argument('--video', type=Path, default=root / 'examples/short.mp4')
parser.add_argument('--output-dir', type=Path, default=root / 'runs/real_court_control')
args = parser.parse_args()
sys.path.insert(0, str(root / 'scripts/line_judge'))
from auto_judge import median_background

out = args.output_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
background, _ = median_background(args.video)
h, w = background.shape[:2]
fps, count = 21, 150
cases = [
    {'name': 'clear_inside', 'start': 12, 'impact_frame': 25,
     'impact_px': [700, 450], 'expected': 'IN'},
    {'name': 'clear_outside_right_sideline', 'start': 60, 'impact_frame': 73,
     'impact_px': [800, 450], 'expected': 'OUT'},
    {'name': 'near_right_sideline', 'start': 108, 'impact_frame': 121,
     'impact_px': [770, 450], 'expected': 'REVIEW'},
]
points = {}
for case in cases:
    for frame in range(case['start'], case['impact_frame'] + 1):
        points[frame] = (case['impact_px'][0],
                         case['impact_px'][1] - 12 * (case['impact_frame'] - frame))

writer = cv2.VideoWriter(str(out / 'real_court_test.mp4'),
                         cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
if not writer.isOpened():
    raise RuntimeError('Could not write MP4')
for i in range(count):
    frame = background.copy()
    cv2.putText(frame, 'CONTROLLED TEST - SYNTHETIC SHUTTLE', (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.64, (255, 255, 255), 2, cv2.LINE_AA)
    if i in points:
        x, y = points[i]
        cv2.circle(frame, (x, y), 9, (10, 10, 10), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 6, (255, 255, 255), -1, cv2.LINE_AA)
    writer.write(frame)
writer.release()

with (out / 'real_court_test_ball.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Frame', 'Visibility', 'X', 'Y'])
    for i in range(count):
        if i in points:
            writer.writerow([i, 1, *points[i]])
        else:
            writer.writerow([i, 0, 0, 0])

(out / 'expected.json').write_text(json.dumps({
    'synthetic_shuttle': True,
    'real_court_background': 'median frame from short.mp4',
    'court_points': '352,342,628,343,944,527,52,532',
    'court_mode': 'singles',
    'purpose': 'Checks line judge with controlled shuttle coordinates on real court imagery; does not test TrackNet tracking accuracy.',
    'cases': cases,
}, indent=2), encoding='utf-8')
print(out)
