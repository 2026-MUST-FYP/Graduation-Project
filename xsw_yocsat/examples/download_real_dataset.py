"""Download the original public TrackNet dataset; never execute archive content."""
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'real_validation'
URL = ('https://nycu1-my.sharepoint.com/:u:/g/personal/tik_m365_nycu_edu_tw/'
       'EWisYhAiai9Ju7L-tQp0ykEBZJd9VQkKqsFrjcqqYIDP-g?e=S0AB1Z&download=1')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / 'TrackNetV2.zip'
    if target.exists():
        raise FileExistsError('Existing completed archive; inspect rather than overwrite')
    partial = target.with_suffix('.zip.part')
    digest = hashlib.sha256()
    start = last = time.monotonic()
    count = 0
    with requests.get(URL, stream=True, timeout=(30, 90)) as response:
        response.raise_for_status()
        content_type = response.headers.get('Content-Type', '')
        if 'zip' not in content_type:
            raise ValueError(f'Expected zip, got {content_type}')
        expected = int(response.headers.get('Content-Length', 0))
        with partial.open('wb') as handle:
            for chunk in response.iter_content(4 * 1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                digest.update(chunk)
                count += len(chunk)
                if time.monotonic() - last > 15:
                    print(f'{count}/{expected} bytes, {count / (time.monotonic()-start)/1e6:.1f} MB/s', flush=True)
                    last = time.monotonic()
        if expected and count != expected:
            raise ValueError('Download length mismatch')
    partial.replace(target)
    record = {'source_page': 'https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw',
              'download_url': URL, 'retrieved_date': '2026-11-05',
              'bytes': count, 'sha256': digest.hexdigest(),
              'elapsed_seconds': time.monotonic()-start,
              'license_note': 'Author publicly supplies data for research; no blanket redistribution license inferred.'}
    (ROOT / 'download_manifest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
