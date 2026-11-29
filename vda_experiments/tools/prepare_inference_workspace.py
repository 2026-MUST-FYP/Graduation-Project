"""Prepare an existing analysis workspace for an explicit, fresh GPU rerun."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    args = p.parse_args()
    if Path(args.name).name != args.name or args.name in {'.', '..'}:
        p.error('--name must be a single directory name')
    work = ROOT / 'reproductions' / args.name
    if not (work / 'deployment/shuttle_diagnostic.py').is_file():
        p.error('Run tools/reproduce_analysis.py for this name first')
    if (work / 'Video-Depth-Anything').exists():
        p.error('Inference workspace already prepared; refusing another preparation')
    backups = []
    old = work / 'outputs/shuttle_diagnostic_20261016'
    for size in (392, 518):
        backups.extend([old / f'inference_{size}_status.json', old / f'depths_{size}_clip32.npz'])
    near = work / 'outputs/shuttle_near_native_20261020'
    backups.extend([near / 'inference_status.json', near / 'depths_714_clip32.npz'])
    for source in backups:
        if not source.is_file() or source.with_name(source.name + '.archived').exists():
            p.error(f'Unexpected state: {source}')
    shutil.copytree(ROOT / 'Video-Depth-Anything', work / 'Video-Depth-Anything',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(ROOT / 'provenance', work / 'provenance')
    for source in backups:
        source.rename(source.with_name(source.name + '.archived'))
    print('Prepared:', work, '\nNo model was run.')


if __name__ == '__main__':
    main()

