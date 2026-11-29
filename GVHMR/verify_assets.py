from pathlib import Path
import hashlib
import json
import sys

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'audit/phase2/freeze/weights_sha256_recomputed.json').read_text(encoding='utf-8'))
checks = []
for item in manifest:
    parts = item['path'].replace('\\', '/').split('/inputs/checkpoints/', 1)
    if len(parts) != 2:
        raise ValueError(f"Unrecognized original path: {item['path']}")
    checks.append((root / 'GVHMR/inputs/checkpoints' / parts[1], item['sha256']))
checks.append((root / 'inputs/original_1_05_02.mp4', 'e8c8fd00dead44dfee36bfbcaa555bc630f04cb043cafae45dab24b292b886b4'))
failed = False
for path, expected in checks:
    if not path.is_file():
        print('MISSING', path.relative_to(root)); failed = True; continue
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    ok = h.hexdigest() == expected
    print('OK' if ok else 'HASH MISMATCH', path.relative_to(root))
    failed |= not ok
sys.exit(int(failed))