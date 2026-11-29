"""Monocular video point detection and causal 2D ROI experiment, not stereo YO-CSA-T."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .detector import YOCSA
from .geometry import crop_roi
from .pipeline import ImageDetector


class MonocularROI:
    """Only past detected points control ROI. No truth or future video frames."""
    def __init__(self, image_size, size=640, refresh=10, reacquire=30):
        if min(size, refresh, reacquire) < 1:
            raise ValueError('ROI settings must be positive')
        self.image_size, self.size = image_size, size
        self.refresh, self.reacquire = refresh, reacquire
        self.history = []
        self.roi = None
        self.last_frame = -1

    def before(self, frame):
        if frame <= self.last_frame:
            raise ValueError('Frames must increase')
        self.last_frame = frame
        if not self.history or frame % self.reacquire == 0:
            self.roi = None
        elif self.roi is None or frame % self.refresh == 0:
            recent = self.history[-6:]
            frames = np.array([x[0] for x in recent], dtype=float)
            points = np.array([x[1] for x in recent])
            if len(recent) >= 2:
                relative = frames - frames[-1]
                coefficients = np.linalg.lstsq(np.c_[relative, np.ones(len(relative))], points, rcond=None)[0]
                center = np.array([frame-frames[-1], 1.]) @ coefficients
            else:
                center = points[-1]
            self.roi = crop_roi(center, self.image_size, self.size)
        return self.roi

    def after(self, frame, center):
        if frame != self.last_frame:
            raise ValueError('Call before(frame) first')
        if center is None:
            self.history.clear()
            self.roi = None
        else:
            center = np.asarray(center, float)
            if center.shape != (2,) or not np.isfinite(center).all():
                raise ValueError('Invalid detected center')
            self.history.append((frame, center))
            self.history = self.history[-6:]


def run(video, weights, output, *, mode='full', imgsz=640, confidence=.25,
        roi_size=640, refresh=10, reacquire=30, device='cpu', limit=None, render=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'Cannot open {video}')
    w, h = (int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError('Video lacks valid frame rate')
    detector = ImageDetector(YOCSA.load_weights(weights, device), size=imgsz, confidence=confidence)
    controller = MonocularROI((w, h), roi_size, refresh, reacquire)
    # Warmup is excluded; all actual decoded frames including first are evaluated.
    detector(np.zeros((h, w, 3), np.uint8))
    writer = None
    if render:
        writer = cv2.VideoWriter(str(output / 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise ValueError('Cannot create output video')
    times, areas = [], []
    frame = 0
    wall_start = time.perf_counter()
    try:
        with (output / 'points.csv').open('w', newline='', encoding='utf-8') as csv_file, (output / 'frames.jsonl').open('w', encoding='utf-8') as detail:
            rows = csv.writer(csv_file)
            rows.writerow(['Frame', 'Visibility', 'X', 'Y'])
            while limit is None or frame < limit:
                ok, image = capture.read()
                if not ok:
                    break
                start = time.perf_counter()
                roi = controller.before(frame) if mode == 'roi' else None
                detections = detector(image, roi)
                selected = detections[0] if detections else None
                center = selected['center'] if selected else None
                if mode == 'roi':
                    controller.after(frame, center)
                elapsed = time.perf_counter()-start
                times.append(elapsed)
                areas.append((roi[2]-roi[0])*(roi[3]-roi[1])/(w*h) if roi else 1.)
                rows.writerow([frame, int(center is not None), *(center if center is not None else [0, 0])])
                detail.write(json.dumps({'frame': frame, 'roi': roi, 'detections': detections, 'seconds': elapsed})+'\n')
                if writer:
                    if roi:
                        cv2.rectangle(image, roi[:2], roi[2:], (255, 128, 0), 2)
                    if center is not None:
                        cv2.circle(image, tuple(np.round(center).astype(int)), 6, (0, 0, 255), 2)
                    writer.write(image)
                frame += 1
    finally:
        capture.release()
        if writer:
            writer.release()
    summary = {'video': str(Path(video).resolve()), 'weights': str(Path(weights).resolve()),
               'mode': mode, 'frames': frame, 'original_size': [w, h], 'video_fps': fps,
               'input_size': imgsz, 'confidence': confidence, 'roi_size': roi_size,
               'refresh_frames': refresh, 'full_search_interval': reacquire,
               'mean_processing_ms': float(np.mean(times)*1000) if times else None,
               'mean_crop_area_fraction': float(np.mean(areas)) if areas else None,
               'wall_seconds': time.perf_counter()-wall_start,
               'note': '2D causal adaptation, not original 3D feedback. Same network input size means cropping does not inherently reduce network FLOPs.'}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=['full', 'roi'], default='full')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--roi-size', type=int, default=640)
    parser.add_argument('--refresh', type=int, default=10)
    parser.add_argument('--reacquire', type=int, default=30)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    print(json.dumps(run(**args), indent=2))


if __name__ == '__main__':
    main()
