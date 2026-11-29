"""Sequential, equal-budget real-data pilot; stop on errors and persist each process state."""
import json
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recover-confirmed-stopped', action='store_true', help='Use only after externally confirming old training/evaluation processes have stopped')
    args = parser.parse_args()
    destination = ROOT / 'validation/real_ablation'
    destination.mkdir(parents=True, exist_ok=True)
    status_path = destination / 'queue_status.json'
    previous = None
    if status_path.exists() and not args.recover_confirmed_stopped:
        raise FileExistsError('Queue status exists; inspect existing process/results before starting another run')
    if args.recover_confirmed_stopped:
        previous = json.loads(status_path.read_text())
        completed = [r for r in previous['runs'] if r['status'] == 'completed' and r.get('returncode') == 0]
        for row in completed:
            path = destination / row['mode']
            with (path / 'results.csv').open(newline='') as handle:
                epochs = list(csv.DictReader(handle))
            if len(epochs) != 20 or not (path / 'weights/reconstruction_best.pt').is_file():
                raise ValueError('Completed run evidence missing; investigate rather than skip')
        archive = (destination / f'interrupted_{int(time.time())}').resolve()
        archive.mkdir()
        paths = [status_path, destination / 'evaluation_job.json']
        for row in previous['runs']:
            if row not in completed:
                paths.extend([destination / row['mode'], destination / (row['mode']+'.log')])
        for path in paths:
            if path.exists():
                source, target = path.resolve(), (archive / path.name).resolve()
                if not source.is_relative_to(destination.resolve()) or not target.is_relative_to(destination.resolve()):
                    raise ValueError('Recovery move outside experiment directory')
                source.rename(target)
        previous['runs'] = completed
        previous['recovery_archive'] = str(archive)
    env = dict(os.environ)
    env.update(YOLO_CONFIG_DIR=str(ROOT / '.ultralytics'), MPLCONFIGDIR=str(ROOT / '.matplotlib'),
               TEMP=str(ROOT / '.tmp'), TMP=str(ROOT / '.tmp'), PYTHONIOENCODING='utf-8',
               PYTHONUNBUFFERED='1')
    state = {'driver_pid': os.getpid(), 'started': time.time(), 'status': 'running', 'runs': [],
             'protocol': '20 epochs, 768 training images, 192 validation images, 640 input, batch4, AdamW .001, nbs4, seed42, random initialization; no augmentation beyond fixed mixed crops.'}
    if previous:
        state['runs'] = previous['runs']
        state['recovery_archive'] = previous['recovery_archive']
        state['recovery_note'] = 'Old processes confirmed absent externally. Completed models retained; interrupted model restarted from original seed and full budget, not partial weight continuation.'
    for mode in ('baseline', 'cot', 'sge', 'full'):
        if any(row['mode'] == mode and row['status'] == 'completed' for row in state['runs']):
            print(f'Preserved completed {mode}', flush=True)
            continue
        command = [sys.executable, '-m', 'yocsat.train', 'train', '--data', str(ROOT / 'data/real_validation/detection_pilot/data.yaml'),
                   '--ablation', mode, '--epochs', '20', '--imgsz', '640', '--batch', '4', '--threads', '8',
                   '--optimizer', 'AdamW', '--lr0', '.001', '--nbs', '4', '--augmentation', 'none',
                   '--project', str(destination), '--name', mode]
        row = {'mode': mode, 'command': command, 'started': time.time(), 'status': 'running'}
        state['runs'].append(row)
        with (destination / (mode+'.log')).open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            row['pid'] = process.pid
            status_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(f'Started {mode}, pid={process.pid}', flush=True)
            code = process.wait()
        row.update(returncode=code, finished=time.time(), status='completed' if code == 0 else 'failed')
        if code != 0:
            state['status'] = 'failed'
            status_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            raise RuntimeError(f'{mode} failed; inspect log')
        status_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
        print(f'Completed {mode}', flush=True)
    state.update(status='completed', finished=time.time())
    status_path.write_text(json.dumps(state, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
