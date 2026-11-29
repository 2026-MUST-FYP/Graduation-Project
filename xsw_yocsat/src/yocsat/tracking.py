"""Causal 3D history fitting and ROI feedback; threshold values are hypotheses."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from .geometry import triangulate, crop_roi


@dataclass
class TrackerConfig:
    sync_tolerance_s: float = .002
    reprojection_px: float = 3.
    prediction_gate_m: float = 1.
    history: int = 12
    degree: int = 2
    roi_size: int = 640
    roi_interval: int = 10
    max_predict_gap_s: float = .1

    def __post_init__(self):
        if self.history < self.degree + 1 or self.degree < 1:
            raise ValueError("History must support polynomial degree >=1")
        if min(self.roi_size, self.roi_interval) < 1:
            raise ValueError("ROI size and interval must be positive")
        if not all(np.isfinite(v) and v > 0 for v in (self.sync_tolerance_s, self.reprojection_px,
                    self.prediction_gate_m, self.max_predict_gap_s)):
            raise ValueError("Thresholds must be finite and positive")


class StereoTracker:
    """One candidate per view, already mapped to original-image coordinates.

    Rejects missing/unsynchronized observations. Predictions are separately
    labelled and never inserted into measurement history. A long measurement
    gap resets the fit before reacquisition to avoid permanent gate lockout.
    """
    def __init__(self, left, right, config=None):
        self.left, self.right = left, right
        self.config = config or TrackerConfig()
        self.history = deque(maxlen=self.config.history)
        self.frame = 0
        self.last_time = None
        self.last_pair = None
        self.rois = [crop_roi(np.array(c.image_size) / 2, c.image_size, self.config.roi_size)
                     for c in (left, right)]

    def predict(self, time):
        if len(self.history) < self.config.degree + 1:
            return None
        times = np.array([item[0] for item in self.history])
        delta = time - times[-1]
        if delta < 0 or delta > self.config.max_predict_gap_s:
            return None
        scale = times[-1] - times[0]
        if scale <= 0:
            return None
        # Centering/scaling avoids ill-conditioning with wall-clock timestamps.
        x = (times - times[-1]) / scale
        points = np.stack([item[1] for item in self.history])
        coefficients = np.polynomial.polynomial.polyfit(x, points, self.config.degree)
        return np.polynomial.polynomial.polyval(delta / scale, coefficients)

    def prepare_frame(self, left_time, right_time):
        """Validate timestamps and reset stale ROI BEFORE image detection."""
        if not np.isfinite([left_time, right_time]).all():
            raise ValueError("Timestamps must be finite seconds")
        time = float((left_time + right_time) / 2)
        if self.last_time is not None and time <= self.last_time:
            raise ValueError("Frame timestamps must strictly increase")
        if self.last_pair is not None and (left_time <= self.last_pair[0] or right_time <= self.last_pair[1]):
            raise ValueError("Each camera timestamp must strictly increase")
        if self.history and time - self.history[-1][0] > self.config.max_predict_gap_s:
            self.history.clear()
            self.rois = [crop_roi(np.array(c.image_size) / 2, c.image_size, self.config.roi_size)
                         for c in (self.left, self.right)]
        return time

    def update(self, left_time, right_time, uv_left=None, uv_right=None):
        time = self.prepare_frame(left_time, right_time)
        self.last_time = time
        self.last_pair = (left_time, right_time)
        predicted = self.predict(time)
        point, error, reason = None, None, None
        if abs(left_time - right_time) > self.config.sync_tolerance_s:
            reason = "unsynchronized"
        elif uv_left is None or uv_right is None:
            reason = "missing_detection"
        else:
            try:
                candidate, error = triangulate(self.left, self.right, uv_left, uv_right,
                                                self.config.reprojection_px)
                if predicted is not None and np.linalg.norm(candidate - predicted) > self.config.prediction_gate_m:
                    reason = "prediction_gate"
                else:
                    point = candidate
                    self.history.append((time, point))
            except ValueError as exc:
                reason = str(exc)
        self.frame += 1
        # Projection of a prior prediction is used, rather than a newly fit observation.
        if self.frame % self.config.roi_interval == 0 and predicted is not None:
            try:
                updated = [crop_roi(c.project(predicted), c.image_size, self.config.roi_size)
                           for c in (self.left, self.right)]
                self.rois = updated
            except ValueError:
                pass
        return {"time_s": time, "measured_world_m": point, "predicted_world_m": predicted,
                "reprojection_px": error, "rejection": reason, "rois": list(self.rois)}
