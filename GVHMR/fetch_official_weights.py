"""Download the four official GVHMR demo checkpoints and verify SHA-256.

Requires gdown. It does not download SMPL/SMPL-X, which require registration.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
catalog = json.loads((root / 'audit/weights_manifest.json').read_text(encoding='utf-8'))
hashes = json.loads((root / 'audit/phase2/freeze/weights_sha256_recomputed.json').read_text(encoding='utf-8'))
expected = {item['path'].replace('\\', '/').rsplit('/inputs/checkpoints/', 1)[-1]: item['sha256'] for item in hashes}
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()
for item in catalog:
    name = item['name']
    if name not in expected or not item.get('required_static') or not item.get('file_id'):
        continue
    dest = root / 'GVHMR/inputs/checkpoints' / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if digest(dest) != expected[name]:
            raise SystemExit(f'Existing file has unexpected hash; will not overwrite: {dest}')
        print('Verified:', name, flush=True)
        continue
    tmp = dest.with_name(dest.name + '.download')
    if tmp.exists():
        raise SystemExit(f'Partial download exists; inspect or remove it: {tmp}')
    print('Downloading:', name, flush=True)
    subprocess.run([sys.executable, '-m', 'gdown', 'https://drive.google.com/uc?id=' + item['file_id'], '-O', str(tmp)], check=True)
    if digest(tmp) != expected[name]:
        raise SystemExit(f'Hash mismatch; kept for inspection: {tmp}')
    tmp.rename(dest)
print('Official model checkpoints verified. Obtain SMPL/SMPL-X separately under their license.')