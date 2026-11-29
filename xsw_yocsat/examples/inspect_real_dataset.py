"""Inspect original archive; extract only CSV and video files with safe paths."""
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'real_validation'


def main():
    destination = ROOT / 'original'
    destination.mkdir(exist_ok=True)
    destination = destination.resolve()
    with ZipFile(ROOT / 'TrackNetV2.zip') as archive:
        entries = archive.infolist()
        inventory = {'files': len(entries), 'extensions': dict(Counter(Path(x.filename).suffix.lower() for x in entries)),
                     'uncompressed_bytes': sum(x.file_size for x in entries),
                     'entries': [{'path': x.filename, 'bytes': x.file_size} for x in entries]}
        (ROOT / 'archive_inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
        for entry in entries:
            if Path(entry.filename).suffix.lower() not in {'.csv', '.mp4', '.avi', '.mov', '.txt', '.md'}:
                continue
            target = (destination / entry.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Unsafe archive path')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open('wb') as output:
                shutil.copyfileobj(source, output)
    videos = []
    for path in sorted(destination.rglob('*')):
        if path.suffix.lower() not in {'.mp4', '.avi', '.mov'}:
            continue
        capture = cv2.VideoCapture(str(path))
        metadata = {'path': str(path.relative_to(destination)), 'opened': capture.isOpened(),
                    'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    'fps': capture.get(cv2.CAP_PROP_FPS),
                    'frames': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        capture.release()
        videos.append(metadata)
    labels = []
    for path in sorted(destination.rglob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            labels.append({'path': str(path.relative_to(destination)), 'columns': reader.fieldnames,
                           'rows': len(rows), 'first_rows': rows[:2]})
    report = {'videos': videos, 'labels': labels}
    (ROOT / 'media_inventory.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'video_count': len(videos), 'csv_count': len(labels),
                      'formats': dict(Counter((f"{v['width']}x{v['height']}@{v['fps']}") for v in videos)),
                      'sample_videos': videos[:2], 'sample_labels': labels[:2]}, indent=2))


if __name__ == '__main__':
    main()
