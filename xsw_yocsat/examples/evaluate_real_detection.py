"""Point-metric model comparison; select thresholds on validation only, then test."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from yocsat.detector import YOCSA
from yocsat.evaluate_points import evaluate, read_points
from yocsat.pipeline import ImageDetector
from yocsat.video import run as run_video

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (.001, .005, .01, .025, .05, .1, .25, .5)


def infer_samples(model, samples):
    detector = ImageDetector(model, size=640, confidence=.001)
    rows = []
    for sample in samples:
        image = cv2.imread(sample['image'])
        if image is None:
            raise ValueError('Missing sample image')
        # Validation and test must be uncropped: no truth-assisted detection.
        if sample['roi'] != [0, 0, image.shape[1], image.shape[0]]:
            raise ValueError('Evaluation crop is not the entire image')
        start = time.perf_counter()
        detection = detector(image)
        rows.append({'id': sample['id'], 'video': sample['video'], 'frame': sample['frame'],
                     'truth': sample['original_point'], 'detection': detection[0] if detection else None,
                     'seconds': time.perf_counter()-start})
    return rows


def metrics(rows, threshold, tolerance):
    truth = {i: np.array(r['truth']) if r['truth'] is not None else None for i, r in enumerate(rows)}
    predictions = {i: np.array(r['detection']['center']) if r['detection'] is not None and r['detection']['confidence'] >= threshold else None for i, r in enumerate(rows)}
    return evaluate(truth, predictions, tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-videos', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(8)
    destination = ROOT / 'validation/real_ablation'
    samples = json.loads((ROOT / 'data/real_validation/detection_pilot/samples.json').read_text())['samples']
    models = ('baseline', 'cot', 'sge', 'full')
    paths = {mode: destination / mode / 'weights/reconstruction_best.pt' for mode in models}
    if any(not path.is_file() for path in paths.values()):
        raise FileNotFoundError('All four trained models must exist; do not silently compare a subset')
    queue = json.loads((destination / 'queue_status.json').read_text())
    if queue['status'] != 'completed':
        raise ValueError('Training queue must complete before final evaluation')
    report = {'note': 'Point-based pilot evaluation, not bounding-box mAP or original paper reproduction.', 'models': {}}
    for mode in models:
        model = YOCSA.load_weights(paths[mode]).eval()
        validation_rows = infer_samples(model, [s for s in samples if s['split'] == 'val'])
        grid = [{'threshold': threshold, 'metrics': metrics(validation_rows, threshold, 10.)} for threshold in THRESHOLDS]
        selected = max(grid, key=lambda x: (x['metrics']['f1'] or 0., x['threshold']))['threshold']
        test_rows = infer_samples(model, [s for s in samples if s['split'] == 'test'])
        report['models'][mode] = {'selected_confidence': selected, 'validation_grid': grid,
                                  'test_by_tolerance': {str(t): metrics(test_rows, selected, t) for t in (5., 10., 20.)},
                                  'test_mean_processing_ms': float(np.mean([r['seconds'] for r in test_rows])*1000)}
        (destination / f'{mode}_point_predictions.json').write_text(json.dumps({'val': validation_rows, 'test': test_rows}, indent=2), encoding='utf-8')
        (destination / 'point_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(mode, json.dumps(report['models'][mode]['test_by_tolerance']['10.0']), flush=True)
    if args.skip_videos:
        return
    records = json.loads((ROOT / 'data/real_validation/split_manifest.json').read_text())['rallies']
    # Assess our complete detector, regardless of whether it beats the baseline.
    confidence = report['models']['full']['selected_confidence']
    video_results = []
    aggregate = {mode: {'truth': {}, 'prediction': {}} for mode in ('full', 'roi')}
    for index, record in enumerate(r for r in records if r['split'] == 'test'):
        truth = read_points(record['label'])
        for mode in ('full', 'roi'):
            output = destination / 'video_evaluation' / record['match'] / Path(record['video']).stem / mode
            summary = run_video(record['video'], paths['full'], output, mode=mode, confidence=confidence, render=index == 0)
            prediction = read_points(output / 'points.csv')
            evaluation = {str(t): evaluate(truth, prediction, t) for t in (5., 10., 20.)}
            coverage = {'visible_frames': 0, 'inside_used_roi': 0}
            for line in (output / 'frames.jsonl').read_text().splitlines():
                detail = json.loads(line)
                point = truth[detail['frame']]
                if point is not None:
                    coverage['visible_frames'] += 1
                    roi = detail['roi']
                    coverage['inside_used_roi'] += int(roi is None or (roi[0] <= point[0] < roi[2] and roi[1] <= point[1] < roi[3]))
            video_results.append({'video': record['video'], 'mode': mode, 'summary': summary, 'metrics': evaluation, 'roi_coverage_diagnostic_only': coverage})
            for frame in truth:
                key = (index, frame)
                aggregate[mode]['truth'][key] = truth[frame]
                aggregate[mode]['prediction'][key] = prediction[frame]
            (destination / 'video_results_partial.json').write_text(json.dumps(video_results, indent=2), encoding='utf-8')
            print(f'Video {index+1} {mode} evaluated', flush=True)
    overall = {mode: {str(t): evaluate(data['truth'], data['prediction'], t) for t in (5., 10., 20.)} for mode, data in aggregate.items()}
    (destination / 'video_comparison.json').write_text(json.dumps({'per_video': video_results, 'aggregate': overall}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
