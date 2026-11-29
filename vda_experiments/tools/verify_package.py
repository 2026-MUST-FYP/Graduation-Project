"""Verify package hashes and recompute the saved 32-frame statistics; no GPU."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numeric', action='store_true', help='also check RGB alignment and residual statistics')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        path = ROOT / row['path']
        if not path.is_file() or path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise SystemExit(f'Missing/changed file: {path}. For LFS files run git lfs pull.')
    for folder in ['deployment', 'tools']:
        for path in (ROOT / folder).glob('*.py'):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    report = {'status': 'passed', 'verified_files': len(manifest['files']), 'numeric': None,
              'model_inference': False, 'full_rally_npz_included': False}
    if args.numeric:
        import cv2
        import numpy as np
        sys.path.insert(0, str(ROOT / 'deployment'))
        from shuttle_diagnostic import local
        source = ROOT / 'outputs/shuttle_diagnostic_20261016'
        with np.load(source / 'selected32_inputs_baseline.npz', allow_pickle=False) as cache:
            ids, xy, rgb = cache['frame_indices'], cache['xy'], cache['rgb']
            existing = cache['depths392_full_context']
        assert np.array_equal(ids, np.arange(187, 219))
        assert existing.shape == (32, 720, 1280) and np.isfinite(existing).all()
        track = read_csv(ROOT / 'data/real_rally_001/trajectory.csv')
        assert len(track) == 517
        assert np.array_equal(xy, [[int(float(track[f]['X'])), int(float(track[f]['Y']))] for f in ids])
        cap = cv2.VideoCapture(str(ROOT / 'data/real_rally_001/video.mp4'))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 517
        assert abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 1e-8
        for frame in range(219):
            ok, bgr = cap.read()
            assert ok
            if frame >= 187:
                assert np.array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), rgb[frame-187])
        cap.release()
        rows = read_csv(ROOT / 'outputs/shuttle_near_native_20261020/paired_frame_comparison.csv')
        assert [int(row['frame']) for row in rows] == list(ids)
        numbers = {}
        for size in [392, 518, 714]:
            folder = ROOT / 'outputs/shuttle_near_native_20261020' if size == 714 else source
            with np.load(folder / f'depths_{size}_clip32.npz', allow_pickle=False) as cache:
                depths = cache['depths']
                assert np.array_equal(cache['frame_indices'], ids)
                assert float(cache['fps']) == 30
            assert depths.shape == (32, 720, 1280) and depths.dtype == np.float32
            assert np.isfinite(depths).all() and (depths >= 0).all()
            ball, controls = [], []
            for i, row in enumerate(rows):
                b = local(depths[i], *xy[i])[0]['center_minus_quadratic5_9_m']
                c = local(depths[i], int(row['control_x']), int(row['control_y']))[0]['center_minus_quadratic5_9_m']
                assert np.isclose(b, float(row[f'{size}_ball_residual_m']), atol=1e-10, rtol=0)
                assert np.isclose(c, float(row[f'{size}_control_residual_m']), atol=1e-10, rtol=0)
                if 200 <= int(row['frame']) <= 217:
                    ball.append(b)
                    controls.append(c)
            ball, controls = np.array(ball), np.array(controls)
            numbers[str(size)] = {'n': len(ball), 'ball_median_abs_m': float(np.median(abs(ball))),
                                  'control_median_abs_m': float(np.median(abs(controls))),
                                  'ball_abs_gt_control_count': int(np.sum(abs(ball) > abs(controls)))}
        report['numeric'] = numbers
        report['source_rgb_matches_cache'] = True
    print(json.dumps(report, indent=2))
    if args.report:
        target = args.report.resolve()
        reserved = {(ROOT / row['path']).resolve() for row in manifest['files']}
        if target in reserved or target == (ROOT / 'MANIFEST.json').resolve():
            raise SystemExit('Refusing to overwrite a packaged artifact with a validation report')
        target.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

