"""Image-to-stereo tracking adapter; inputs require actual camera calibration."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.utils.ops import non_max_suppression
from .geometry import Camera
from .tracking import StereoTracker


def load_calibration(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if data.get('units') != 'metres' or data.get('extrinsics') != 'world_to_camera':
        raise ValueError("Calibration must declare metres and world_to_camera")
    return tuple(Camera(**data[name]) for name in ('left', 'right'))


def prepare_image(image, roi=None, size=640):
    """BGR uint8 to RGB float tensor, with exact rounded resize transform."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR HxWx3 image")
    if size < 32 or size % 32:
        raise ValueError("Input size must be a positive multiple of 32")
    h, w = image.shape[:2]
    roi = (0, 0, w, h) if roi is None else tuple(roi)
    if len(roi) != 4 or any(int(v) != v for v in roi):
        raise ValueError("ROI must contain four integers")
    x0, y0, x1, y1 = map(int, roi)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI outside image")
    crop = image[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    ratio = min(size/cw, size/ch)
    rw, rh = max(1, round(cw*ratio)), max(1, round(ch*ratio))
    px, py = (size-rw)//2, (size-rh)//2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[py:py+rh, px:px+rw] = cv2.resize(crop, (rw, rh))
    tensor = torch.from_numpy(np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))).float()/255
    return tensor[None], {'origin': (x0, y0), 'scale': (rw/cw, rh/ch),
                          'padding': (px, py), 'roi': (x0, y0, x1, y1)}


def restore_boxes(boxes, transform):
    result = np.array(boxes, dtype=float, copy=True).reshape(-1, 4)
    for axis in range(2):
        result[:, axis::2] = ((result[:, axis::2]-transform['padding'][axis]) /
                              transform['scale'][axis]+transform['origin'][axis])
        result[:, axis::2] = np.clip(result[:, axis::2], transform['roi'][axis], transform['roi'][axis+2])
    return result


class ImageDetector:
    def __init__(self, model, size=640, confidence=.25, iou=.7):
        if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
            raise ValueError("Confidence and IoU must be in [0,1]")
        self.model = model.eval()
        self.size, self.confidence, self.iou = size, confidence, iou

    def __call__(self, image, roi=None):
        tensor, transform = prepare_image(image, roi, self.size)
        parameter = next(self.model.parameters())
        with torch.no_grad():
            prediction = self.model(tensor.to(device=parameter.device, dtype=parameter.dtype))[0]
            selected = non_max_suppression(prediction, self.confidence, self.iou, max_det=10)[0]
        selected = selected.cpu().numpy()
        boxes = restore_boxes(selected[:, :4], transform)
        detections = []
        for box, row in zip(boxes, selected):
            if box[2] > box[0] and box[3] > box[1]:
                detections.append({'box_xyxy': box.tolist(), 'center': ((box[:2]+box[2:])/2).tolist(),
                                   'confidence': float(row[4]), 'class_id': int(row[5])})
        return sorted(detections, key=lambda item: item['confidence'], reverse=True)


class StereoImagePipeline:
    """Highest-confidence candidate per view is an explicit association baseline."""
    def __init__(self, detector, left, right, config=None):
        self.detector = detector
        self.tracker = StereoTracker(left, right, config)

    def update(self, left_image, right_image, left_time, right_time):
        for image, camera in zip((left_image, right_image), (self.tracker.left, self.tracker.right)):
            if (image.shape[1], image.shape[0]) != camera.image_size:
                raise ValueError("Image size differs from calibration; recalibrate or rescale intrinsics explicitly")
        self.tracker.prepare_frame(left_time, right_time)
        used_rois = list(self.tracker.rois)
        detections = [self.detector(im, roi) for im, roi in zip((left_image, right_image), used_rois)]
        centers = [items[0]['center'] if items else None for items in detections]
        result = self.tracker.update(left_time, right_time, *centers)
        result.update({'left_detections': detections[0], 'right_detections': detections[1], 'used_rois': used_rois})
        return result


def json_ready(value):
    """Strict JSON: nonfinite numbers become null, never nonstandard NaN tokens."""
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value
