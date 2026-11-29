"""Freeze match-disjoint splits, validate label alignment, and save visual spot checks."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from yocsat.evaluate_points import read_points

ROOT = Path(__file__).resolve().parents[1] / 'data/real_validation'


def main():
    inventory = json.loads((ROOT / 'media_inventory.json').read_text(encoding='utf-8'))
    original = ROOT / 'original'
    rallies, problems = [], []
    for video in inventory['videos']:
        relative = Path(video['path'])
        category, match = relative.parts[1:3]
        number = int(match.removeprefix('match'))
        split = 'test' if category == 'Test' else ('val' if number >= 19 else 'train') if category == 'Professional' else 'domain_holdout'
        path = original / relative
        label = path.parent.parent / 'csv' / (path.stem + '_ball.csv')
        points = read_points(label)
        if set(points) != set(range(video['frames'])):
            capture = cv2.VideoCapture(str(path))
            actual = 0
            while capture.grab():
                actual += 1
            capture.release()
            video['container_frames'] = video['frames']
            video['frames'] = actual
            if set(points) != set(range(actual)):
                problems.append({'video': video['path'], 'reason': 'Frame ID/count mismatch after decoding',
                                 'video_frames': actual, 'container_frames': video['container_frames'], 'labels': len(points)})
                continue
        visible = np.array([p for p in points.values() if p is not None])
        if len(visible) and (np.any(visible < 0) or np.any(visible >= [video['width'], video['height']])):
            problems.append({'video': video['path'], 'reason': 'Visible point outside image'})
            continue
        rallies.append(dict(video, video=str(path.resolve()), label=str(label.resolve()),
                            category=category, match=match, split=split, visible_frames=len(visible)))
    if problems:
        (ROOT / 'label_problems.json').write_text(json.dumps(problems, indent=2), encoding='utf-8')
    else:
        (ROOT / 'label_problems.json').write_text('[]', encoding='utf-8')
    report = {'protocol': 'Professional matches1-18 train,19-23 validation; original Test untouched; Amateur domain holdout',
              'seed': 42, 'excluded_rallies': problems, 'split_counts': dict(Counter(r['split'] for r in rallies)),
              'frame_counts': {s: sum(r['frames'] for r in rallies if r['split'] == s) for s in sorted(set(r['split'] for r in rallies))},
              'rallies': rallies}
    (ROOT / 'split_manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    panels = []
    for split in ['train', 'val', 'test', 'domain_holdout']:
        record = next(r for r in rallies if r['split'] == split)
        points = read_points(record['label'])
        indices = [f for f, p in points.items() if p is not None]
        frame = indices[len(indices)//2]
        capture = cv2.VideoCapture(record['video'])
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise ValueError('Cannot decode spot check')
        xy = points[frame].astype(int)
        cv2.circle(image, tuple(xy), 12, (0, 0, 255), 2)
        cv2.putText(image, f"{split} {record['match']} frame{frame}", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        panels.append(cv2.resize(image, (640, 360)))
    cv2.imwrite(str(ROOT / 'label_spot_checks.jpg'), np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0))
    print(json.dumps({k: v for k, v in report.items() if k != 'rallies'}, indent=2))


if __name__ == '__main__':
    main()
