"""Explicit timestamped image manifest or original-coordinate detection CSV."""
import argparse
import csv
import json
from pathlib import Path
import cv2
from .pipeline import load_calibration, StereoImagePipeline, ImageDetector, json_ready
from .tracking import StereoTracker
from .detector import YOCSA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['images', 'detections'])
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--input', required=True, help='CSV file; see docs/input_formats.md')
    parser.add_argument('--output', required=True, help='JSONL output')
    parser.add_argument('--weights', help='Reconstruction-format detector weights; required for images')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.mode == 'images' and not args.weights:
        parser.error('images mode requires --weights; no implicit random model')
    left, right = load_calibration(args.calibration)
    if args.mode == 'images':
        pipeline = StereoImagePipeline(ImageDetector(YOCSA.load_weights(args.weights, args.device)), left, right)
    else:
        tracker = StereoTracker(left, right)
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if source == output:
        raise ValueError('Output must not overwrite input')
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding='utf-8-sig', newline='') as stream, output.open('w', encoding='utf-8') as target:
        rows = csv.DictReader(stream)
        for index, row in enumerate(rows):
            times = float(row['left_time_s']), float(row['right_time_s'])
            if args.mode == 'images':
                images = []
                for side in ('left', 'right'):
                    path = source.parent / row[side+'_image']
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f'Cannot read image: {path}')
                    images.append(image)
                result = pipeline.update(*images, *times)
            else:
                centers = []
                for side in ('left', 'right'):
                    values = row[side+'_u'].strip(), row[side+'_v'].strip()
                    if bool(values[0]) != bool(values[1]):
                        raise ValueError(f'Incomplete {side} coordinate at row {index+2}')
                    centers.append([float(v) for v in values] if values[0] else None)
                result = tracker.update(*times, *centers)
                result['left_center_px'], result['right_center_px'] = centers
            if args.mode == 'images':
                for side in ('left', 'right'):
                    items = result[side+'_detections']
                    result[side+'_center_px'] = items[0]['center'] if items else None
            result['left_time_s'], result['right_time_s'] = times
            result['frame_index'] = index
            target.write(json.dumps(json_ready(result), allow_nan=False)+'\n')
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
