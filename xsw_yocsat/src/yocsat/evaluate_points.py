"""Point-label evaluation; explicitly NOT bounding-box mAP or official TrackNet metrics."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read_points(path):
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            frame = int(row['Frame'])
            visibility = int(row['Visibility'])
            if frame in result or frame < 0 or visibility not in (0, 1):
                raise ValueError('Frames must be unique and nonnegative; Visibility must be 0/1')
            xy = np.array([float(row['X']), float(row['Y'])]) if visibility else None
            if xy is not None and not np.isfinite(xy).all():
                raise ValueError('Visible coordinates must be finite')
            result[frame] = xy
    if not result:
        raise ValueError('Empty point file')
    return result


def evaluate(truth, prediction, tolerance_px=5.):
    if not np.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError('Tolerance must be finite and positive')
    if set(truth) != set(prediction):
        raise ValueError('Frame IDs must match exactly; do not silently drop unevaluated frames')
    tp = fp = fn = tn = misplaced = 0
    errors = []
    for frame, target in truth.items():
        proposed = prediction[frame]
        if target is None:
            if proposed is None:
                tn += 1
            else:
                fp += 1
        elif proposed is None:
            fn += 1
        else:
            error = float(np.linalg.norm(proposed-target))
            errors.append(error)
            if error <= tolerance_px:
                tp += 1
            else:
                # One incorrect localization yields a spurious detection and a missed target.
                fp += 1
                fn += 1
                misplaced += 1
    precision = tp/(tp+fp) if tp+fp else None
    recall = tp/(tp+fn) if tp+fn else None
    return {'metric': 'custom single-point tolerance evaluation, not box mAP',
            'tolerance_original_pixels': tolerance_px, 'frames': len(truth),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'mislocalized_frames': misplaced,
            'precision': precision, 'recall': recall,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'mean_error_when_both_visible_px': float(np.mean(errors)) if errors else None,
            'median_error_when_both_visible_px': float(np.median(errors)) if errors else None,
            'error_sample_count': len(errors)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth', required=True)
    parser.add_argument('--prediction', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tolerance-px', type=float, default=5.)
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    if destination in (Path(args.truth).resolve(), Path(args.prediction).resolve()):
        raise ValueError('Output must not overwrite input')
    result = evaluate(read_points(args.truth), read_points(args.prediction), args.tolerance_px)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
