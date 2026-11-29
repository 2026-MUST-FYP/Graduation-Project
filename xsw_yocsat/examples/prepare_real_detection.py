"""Create a reproducible real-image pilot set with explicit point-derived proxy boxes."""
import json
from pathlib import Path

import cv2
import numpy as np

from yocsat.evaluate_points import read_points

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'data/real_validation/split_manifest.json'
    records = json.loads(source.read_text(encoding='utf-8'))['rallies']
    destination = ROOT / 'data/real_validation/detection_pilot'
    if (destination / 'samples.json').exists():
        raise FileExistsError('Frozen dataset already exists; do not silently resample')
    rng = np.random.default_rng(42)
    samples = []
    for split, target_count in [('train', 768), ('val', 192), ('test', 192)]:
        pool = [r for r in records if r['split'] == split]
        selected = []
        candidates = [rng.permutation(r['frames']).tolist() for r in pool]
        while len(selected) < target_count:
            for record, frames in zip(pool, candidates):
                if frames and len(selected) < target_count:
                    selected.append((record, frames.pop()))
        for child in ['images', 'labels']:
            (destination / child / split).mkdir(parents=True, exist_ok=True)
        for record in pool:
            wanted = sorted(frame for r, frame in selected if r is record)
            points = read_points(record['label'])
            capture = cv2.VideoCapture(record['video'])
            for frame in wanted:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f'Decode failed {record["video"]} {frame}')
                center = points[frame]
                # Mix original full frames and ball-containing 640 crops in training only.
                # Validation/test images never use truth to choose their field of view.
                roi = [0, 0, record['width'], record['height']]
                if split == 'train' and rng.random() < .5:
                    if center is not None:
                        # Keep the entire 12px proxy box inside the crop whenever possible.
                        xlow, xhigh = max(0, int(np.ceil(center[0]+6-640))), min(record['width']-640, int(np.floor(center[0]-6)))
                        ylow, yhigh = max(0, int(np.ceil(center[1]+6-640))), min(record['height']-640, int(np.floor(center[1]-6)))
                        if xhigh >= xlow and yhigh >= ylow:
                            x, y = int(rng.integers(xlow, xhigh+1)), int(rng.integers(ylow, yhigh+1))
                            roi = [x, y, x+640, y+640]
                    else:
                        x = int(rng.integers(record['width']-640+1))
                        y = int(rng.integers(record['height']-640+1))
                        roi = [x, y, x+640, y+640]
                x0, y0, x1, y1 = roi
                crop = image[y0:y1, x0:x1]
                h, w = crop.shape[:2]
                identifier = f"{record['match']}_{Path(record['video']).stem}_{frame:06d}"
                image_path = destination / 'images' / split / (identifier+'.jpg')
                if not cv2.imwrite(str(image_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise ValueError('Cannot write extracted frame')
                label = ''
                if center is not None:
                    local = center - [x0, y0]
                    lo, hi = np.maximum(local-6, 0), np.minimum(local+6, [w, h])
                    box_center, size = (lo+hi)/2/[w, h], (hi-lo)/[w, h]
                    label = '0 '+' '.join(f'{value:.9f}' for value in np.r_[box_center, size])+'\n'
                (destination / 'labels' / split / (identifier+'.txt')).write_text(label, encoding='utf-8')
                samples.append({'split': split, 'id': identifier, 'video': record['video'], 'frame': frame,
                                'original_point': center.tolist() if center is not None else None,
                                'roi': roi, 'image': str(image_path.resolve())})
            capture.release()
        print(f'{split}: {target_count} real images', flush=True)
    manifest = {'source_manifest': str(source), 'seed': 42, 'proxy_box_size_original_px': 12,
                'note': 'Point-derived proxy boxes, not human object extents; box mAP is only a training diagnostic.',
                'samples': samples}
    (destination / 'samples.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (destination / 'data.yaml').write_text(f'path: {destination.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: shuttlecock\n', encoding='utf-8')


if __name__ == '__main__':
    main()
