"""Stage saved inputs in a new directory and reproduce analyses without a model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]


def copy_input(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # Only immutable binary inputs may share an inode. Generated text and figures
    # always use separate files so analysis cannot alter the archived evidence.
    if source.suffix.lower() in {'.npz', '.mp4', '.pth'}:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='analysis_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in {'.', '..'}:
        parser.error('--name must be a single directory name')
    work = ROOT / 'reproductions' / args.name
    steps = [
        ['shuttle_compare.py'],
        ['shuttle_background_control.py', 'analyze'],
        ['analyze_vda_temporal.py'],
        ['analyze_shuttle_near_native.py'],
    ]
    if args.dry_run:
        print(json.dumps({'workspace': str(work), 'steps': steps, 'model_inference': False}, indent=2))
        return
    if work.exists():
        raise SystemExit(f'Refusing to overwrite an existing reproduction: {work}')
    work.mkdir(parents=True)
    shutil.copytree(ROOT / 'deployment', work / 'deployment',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for source in (ROOT / 'data').rglob('*'):
        if source.is_file():
            copy_input(source, work / source.relative_to(ROOT))
    folders = ['shuttle_diagnostic_20261016', 'shuttle_background_control_20261016',
               'shuttle_near_native_20261020']
    for folder in folders:
        for source in (ROOT / 'outputs' / folder).iterdir():
            if source.is_file() and source.suffix in {'.npz', '.json', '.csv'}:
                copy_input(source, work / source.relative_to(ROOT))
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(work / '.mpl-cache'))
    results = []
    for step in steps:
        print('Running:', ' '.join(step), flush=True)
        with (work / (Path(step[0]).stem + '.log')).open('w', encoding='utf-8') as log:
            process = subprocess.run([sys.executable, '-B', str(work / 'deployment' / step[0]), *step[1:]],
                                     cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        results.append({'script': step[0], 'returncode': process.returncode})
        if process.returncode:
            raise SystemExit(f'Analysis failed; inspect {work / (Path(step[0]).stem + ".log")}')
    # Numeric reproducibility is checked separately from PNG bytes (font/platform dependent).
    import csv
    import math
    tables = [
        'shuttle_diagnostic_20261016/paired_frame_comparison.csv',
        'shuttle_background_control_20261016/paired_frame_residuals.csv',
        'vda_temporal_context_20261017/paired_context_differences.csv',
        'shuttle_near_native_20261020/paired_frame_comparison.csv',
    ]
    checks = []
    for relative in tables:
        def rows(path):
            with path.open(encoding='utf-8-sig', newline='') as stream:
                return list(csv.DictReader(stream))
        old, new = rows(ROOT / 'outputs' / relative), rows(work / 'outputs' / relative)
        assert len(old) == len(new), relative
        max_error = 0.0
        for before, after in zip(old, new):
            assert before.keys() == after.keys(), relative
            for key in before:
                if before[key] == after[key]:
                    continue
                try:
                    a, b = float(before[key]), float(after[key])
                except ValueError:
                    raise AssertionError((relative, key, before[key], after[key]))
                if math.isnan(a) and math.isnan(b):
                    continue
                assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (relative, key, a, b)
                max_error = max(max_error, abs(a-b))
        checks.append({'csv': relative, 'rows': len(old), 'max_numeric_difference': max_error})
    report = {'status': 'passed', 'model_inference': False, 'steps': results, 'csv_checks': checks}
    (work / 'reproduction_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('Reproduced outputs:', work / 'outputs')


if __name__ == '__main__':
    main()

