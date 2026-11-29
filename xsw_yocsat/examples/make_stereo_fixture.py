"""Create clearly labelled synthetic calibration/detections for the CLI."""
import csv
import json
from pathlib import Path
import numpy as np
from yocsat.geometry import Camera


def main():
    root = Path(__file__).resolve().parents[1] / 'validation' / 'stereo_fixture'
    root.mkdir(parents=True, exist_ok=True)
    camera = {'K': [[1200, 0, 960], [0, 1200, 540], [0, 0, 1]],
              'R': np.eye(3).tolist(), 't': [0, 0, 0], 'distortion': [0]*5, 'image_size': [1920, 1080]}
    right_data = dict(camera, t=[-.8, 0, 0])
    calibration = {'synthetic_only': True, 'units': 'metres', 'extrinsics': 'world_to_camera',
                   'left': camera, 'right': right_data}
    (root/'calibration.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    left, right = Camera(**camera), Camera(**right_data)
    truths = []
    with (root/'detections.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['left_time_s', 'right_time_s', 'left_u', 'left_v', 'right_u', 'right_v'])
        for i in range(40):
            t = i/160
            point = np.array([.2 + t, -.1 + 2*t - 4.9*t*t, 6+2*t])
            truths.append(point.tolist())
            uv = [*left.project(point), *right.project(point)]
            if 12 <= i <= 14:
                uv = ['', '', '', '']
            writer.writerow([t, t, *uv])
    (root/'truth.json').write_text(json.dumps(truths), encoding='utf-8')
    print(root)


if __name__ == '__main__':
    main()
