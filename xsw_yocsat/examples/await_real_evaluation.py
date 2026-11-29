"""Continue the authorized local experiment after its training queue completes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'validation/real_ablation'


def main():
    status = DESTINATION / 'evaluation_job.json'
    if status.exists():
        raise FileExistsError('Inspect existing evaluation job before starting another')
    state = {'status': 'waiting_for_training', 'pid': os.getpid(), 'started': time.time()}
    status.write_text(json.dumps(state, indent=2), encoding='utf-8')
    while True:
        try:
            queue = json.loads((DESTINATION / 'queue_status.json').read_text())
        except json.JSONDecodeError:
            # The trainer may be in the middle of replacing its small status file.
            time.sleep(1)
            continue
        if queue['status'] == 'failed':
            state.update(status='training_failed', finished=time.time())
            status.write_text(json.dumps(state, indent=2), encoding='utf-8')
            raise RuntimeError('Training failed; no partial-model comparison performed')
        if queue['status'] == 'completed':
            break
        state['last_checked'] = time.time()
        status.write_text(json.dumps(state, indent=2), encoding='utf-8')
        time.sleep(30)
    env = dict(os.environ)
    env.update(YOLO_CONFIG_DIR=str(ROOT / '.ultralytics'), MPLCONFIGDIR=str(ROOT / '.matplotlib'),
               TEMP=str(ROOT / '.tmp'), TMP=str(ROOT / '.tmp'), PYTHONIOENCODING='utf-8',
               PYTHONUNBUFFERED='1')
    command = [sys.executable, '-u', str(ROOT / 'examples/evaluate_real_detection.py')]
    state.update(status='evaluating', evaluation_started=time.time(), command=command)
    with (DESTINATION / 'evaluation.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        state['evaluation_pid'] = process.pid
        status.write_text(json.dumps(state, indent=2), encoding='utf-8')
        print('Training completed; evaluating all four models and full/ROI videos.', flush=True)
        code = process.wait()
    state.update(status='completed' if code == 0 else 'failed', returncode=code, finished=time.time())
    status.write_text(json.dumps(state, indent=2), encoding='utf-8')
    if code:
        raise RuntimeError('Evaluation failed; inspect evaluation.log')
    print('Evaluation completed; results still require review.', flush=True)


if __name__ == '__main__':
    main()
